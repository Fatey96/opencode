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
}

// Connection and gateway settings a provider's plugin or config sets for the provider as a whole. Models routed through
// another provider's package (or an OpenAI/Anthropic-compatible proxy) would otherwise forward them as request options.
// `owners: []` marks plugin-consumed config keys that no known runtime package reads; `inheritOnly` preserves explicit
// model and variant overrides when a non-alias provider routes a model through another package.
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
  "snowflake-cortex": [{ keys: ["account", "token"], owners: [] }],
  venice: [{ keys: ["queryParams"], owners: ["venice", "azure", "openai", "aisdk-openai-compatible"] }],
} as const satisfies Record<string, readonly Rule[]>

type SourceID = keyof typeof CONNECTION_SETTINGS
type ConnectionKey = (typeof CONNECTION_SETTINGS)[SourceID][number]["keys"][number]

function isSourceID(id: string | undefined): id is SourceID {
  return id !== undefined && Object.hasOwn(CONNECTION_SETTINGS, id)
}

// Filter before provider, model, and variant overlays so explicit alias, model, and variant settings still win.
export function inheritedSettings(provider: Provider.Info | undefined, specifier: string | undefined) {
  if (!provider?.settings) return
  const omit = omittedKeys(
    [provider.canonical === undefined ? provider.id : undefined, packageOwner(provider.package)],
    specifier ?? provider.package,
    true,
  )
  return omit.length === 0 ? provider.settings : Struct.omit(provider.settings, omit)
}

export function foreignConnectionKeys(
  model: { readonly providerID: string; readonly canonical?: string },
  specifier: string | undefined,
) {
  return omittedKeys([model.canonical === undefined ? model.providerID : undefined], specifier, false)
}

function omittedKeys(
  sources: readonly (string | undefined)[],
  specifier: string | undefined,
  includeInheritOnly: boolean,
) {
  const rules = Array.from(new Set(sources))
    .filter(isSourceID)
    .flatMap((id): readonly Rule<ConnectionKey>[] => CONNECTION_SETTINGS[id])
  if (rules.length === 0) return []
  const target = packageOwner(specifier)
  // Custom third-party packages own their constructor and request settings.
  if (!target) return []
  return rules.flatMap((rule) => {
    if (!includeInheritOnly && rule.inheritOnly) return []
    if (rule.owners.includes(target)) return []
    return rule.keys
  })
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
