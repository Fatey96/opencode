import { Struct } from "effect"
import { AISDKNative } from "../aisdk-native.js"
import { Provider } from "../provider.js"
import { ProviderPackages } from "../provider-packages.js"

// models.dev and Console name a transcription model's wire protocol instead of a provider package. The generic entrypoint
// serves that protocol on any host at the model's base URL.
export const transcriptionEntrypoints: ReadonlyMap<string, string> = new Map([
  ["@opencode/ai/protocols/openai-transcription", "@opencode/ai/providers/openai-compatible/transcriptions"],
])

type Rule<K extends string = string> = {
  readonly keys: readonly K[]
  readonly owners: readonly string[]
  readonly inheritOnly?: true
  readonly cloneOnly?: true
  readonly primaryOnly?: true
}

// Connection and gateway settings a provider's plugin or config sets for the provider as a whole. Models routed through
// another provider's package (or an OpenAI/Anthropic-compatible proxy) would otherwise forward them as request options.
// - `owners: []` marks plugin-consumed config keys that no known runtime package reads (`primaryOnly` scopes them to the
//   built-in provider ID itself, never canonical aliases).
// - `inheritOnly` preserves explicit model and variant overrides (`region`).
// - `cloneOnly` strips ambiguous gateway-option names (`metadata`, `cacheKey`, ...) when cloning a canonical source onto a
//   foreign package (or when a model on that package switches packages), so explicit settings written on the alias, model,
//   or variant itself still win.
const CONNECTION_SETTINGS = {
  alibaba: [
    { keys: ["workspaceID"], owners: ["alibaba"] },
    { keys: ["region"], owners: ["alibaba", "amazon-bedrock"], inheritOnly: true },
  ],
  "amazon-bedrock": [
    {
      keys: [
        "profile",
        "credentials",
        "auth",
        "accessKeyId",
        "secretAccessKey",
        "sessionToken",
        "credentialProvider",
        "bearerToken",
        "endpoint",
      ],
      owners: ["amazon-bedrock"],
    },
    { keys: ["region"], owners: ["amazon-bedrock", "alibaba"], inheritOnly: true },
  ],
  azure: [
    { keys: ["resourceName", "apiVersion", "useDeploymentBasedUrls"], owners: ["azure"] },
    { keys: ["queryParams"], owners: ["azure", "openai", "venice", "aisdk-openai-compatible"] },
  ],
  "cloudflare-ai-gateway": [
    { keys: ["accountId", "gatewayId"], owners: ["cloudflare-ai-gateway", "cloudflare-workers-ai"] },
    {
      keys: ["cacheTtl", "cacheKey", "skipCache", "collectLog", "metadata"],
      owners: ["cloudflare-ai-gateway"],
      inheritOnly: true,
      cloneOnly: true,
    },
  ],
  "cloudflare-workers-ai": [
    { keys: ["accountId", "gatewayId"], owners: ["cloudflare-workers-ai", "cloudflare-ai-gateway"] },
  ],
  gitlab: [{ keys: ["instanceUrl"], owners: ["gitlab"] }],
  "google-vertex": [
    { keys: ["location"], owners: ["google-vertex"] },
    { keys: ["project"], owners: ["google-vertex", "openai"] },
  ],
  openai: [
    { keys: ["organization"], owners: ["openai"] },
    { keys: ["project"], owners: ["openai", "google-vertex"] },
    { keys: ["queryParams"], owners: ["openai", "azure", "venice", "aisdk-openai-compatible"] },
  ],
  "snowflake-cortex": [{ keys: ["account", "token"], owners: [], primaryOnly: true }],
  venice: [{ keys: ["queryParams"], owners: ["venice", "azure", "openai", "aisdk-openai-compatible"] }],
} as const satisfies Record<string, readonly Rule[]>

type SourceID = keyof typeof CONNECTION_SETTINGS
type ConnectionKey = (typeof CONNECTION_SETTINGS)[SourceID][number]["keys"][number]

function isSourceID(id: string | undefined): id is SourceID {
  return id !== undefined && Object.hasOwn(CONNECTION_SETTINGS, id)
}

// Filters settings copied from `source` when `overlayProvider` clones a canonical provider or switches its package,
// before the alias's own `item.settings` are merged on top. Keeps `inheritOnly` non-clone keys (like `region`) on the
// provider so `${AWS_REGION}` URL templates and compatible per-model packages (like `alibaba`) still see them.
export function clonedProviderSettings(source: Provider.Info | undefined, targetSpecifier: string | undefined) {
  if (!source?.settings) return
  const omit = omittedKeys({
    primaryID: source.canonical === undefined ? source.id : undefined,
    canonicalID: source.canonical ?? source.id,
    packageID: packageOwner(source.package),
    specifier: targetSpecifier ?? source.package,
    includeInheritOnly: false,
    includeCloneOnly: true,
  })
  return omit.length === 0 ? source.settings : Struct.omit(source.settings, omit)
}

// Filter before model and variant overlays so explicit model and variant settings still win.
export function inheritedSettings(provider: Provider.Info | undefined, specifier: string | undefined) {
  if (!provider?.settings) return
  const omit = omittedKeys({
    primaryID: provider.canonical === undefined ? provider.id : undefined,
    canonicalID: provider.canonical ?? provider.id,
    packageID: packageOwner(provider.package),
    specifier: specifier ?? provider.package,
    includeInheritOnly: true,
    includeCloneOnly: false,
  })
  return omit.length === 0 ? provider.settings : Struct.omit(provider.settings, omit)
}

export function foreignConnectionKeys(
  model: { readonly providerID: string; readonly canonical?: string },
  specifier: string | undefined,
) {
  return omittedKeys({
    primaryID: model.canonical === undefined ? model.providerID : undefined,
    canonicalID: model.canonical ?? model.providerID,
    packageID: undefined,
    specifier,
    includeInheritOnly: false,
    includeCloneOnly: false,
  })
}

function omittedKeys(input: {
  readonly primaryID: string | undefined
  readonly canonicalID: string | undefined
  readonly packageID: string | undefined
  readonly specifier: string | undefined
  readonly includeInheritOnly: boolean
  readonly includeCloneOnly: boolean
}) {
  const target = packageOwner(input.specifier)
  // Custom third-party packages own their constructor and request settings.
  if (!target) return []
  const out: ConnectionKey[] = []
  const collect = (id: string | undefined, allowCloneOnly: boolean, isPrimary: boolean) => {
    if (!isSourceID(id)) return
    const rules: readonly Rule<ConnectionKey>[] = CONNECTION_SETTINGS[id]
    for (const rule of rules) {
      if (rule.primaryOnly && !isPrimary) continue
      if (rule.cloneOnly) {
        if (!allowCloneOnly) continue
      } else if (rule.inheritOnly && !input.includeInheritOnly) {
        continue
      }
      if (rule.owners.includes(target)) continue
      out.push(...rule.keys)
    }
  }
  collect(input.primaryID, input.includeCloneOnly, true)
  if (input.canonicalID !== input.primaryID) collect(input.canonicalID, input.includeCloneOnly, false)
  if (input.packageID !== input.primaryID && input.packageID !== input.canonicalID) {
    // `packageID` reflects the provider's own current `provider.package`, so a model overriding away from a
    // `cloudflare-ai-gateway` provider still drops `cloneOnly` gateway keys even without going through `overlayProvider`.
    collect(input.packageID, true, false)
  }
  return out
}

export function stripPackageVersion(name: string) {
  if (name.includes(":")) return name
  if (name.startsWith("@")) return name.replace(/^(@[^/@]+\/[^/@]+)@[^/]+/, "$1")
  return name.replace(/^([^/@]+)@[^/]+/, "$1")
}

function packageOwner(specifier: string | undefined) {
  if (!specifier) return undefined
  const name = stripPackageVersion(Provider.packageName(specifier))
  const resolved = transcriptionEntrypoints.get(name) ?? name
  const builtin = ProviderPackages.get(resolved)?.provider
  if (builtin) return builtin
  if (resolved === "@opencode/ai/providers/amazon-bedrock-mantle") return Provider.ID.amazonBedrock
  if (resolved.startsWith("@opencode/ai/providers/google-vertex-")) return Provider.ID.googleVertex
  if (resolved === "@ai-sdk/openai-compatible" || resolved.startsWith("@ai-sdk/openai-compatible/"))
    return "aisdk-openai-compatible"
  if (resolved === "gitlab-ai-provider" || resolved.startsWith("gitlab-ai-provider/")) return Provider.ID.gitlab
  if (AISDKNative.SAP_AI_CORE_PACKAGES.includes(resolved)) return "sap-ai-core"
  const mapped = AISDKNative.native(resolved, { providerID: "" })
  if (mapped) return ProviderPackages.get(mapped)?.provider
  if (resolved.startsWith("@ai-sdk/")) return resolved.slice("@ai-sdk/".length).split("/")[0]
  return undefined
}
