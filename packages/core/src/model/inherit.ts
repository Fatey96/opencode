import { isDeepStrictEqual } from "node:util"
import { isRecord } from "@opencode/util/record"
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
  readonly gatewayOption?: true
}

// Connection and gateway settings a provider's plugin or config sets for the provider as a whole. Models routed through
// another provider's package (or an OpenAI/Anthropic-compatible proxy) would otherwise forward them as request options.
// - `owners: []` marks plugin-consumed config keys that no known runtime package reads (custom third-party packages still
//   keep their settings via `!target`).
// - `inheritOnly` preserves explicit model and variant overrides (`region`).
// - `gatewayOption` marks option names (`metadata`, `cacheKey`, ...) that Cloudflare AI Gateway turns into headers while
//   generic proxies may accept as request options when set explicitly on a foreign-packaged alias, model, or variant.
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
      gatewayOption: true,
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

// Filter before model and variant overlays so explicit model and variant settings still win.
export function inheritedSettings(
  provider: Provider.Info | undefined,
  specifier: string | undefined,
  canonical?: Provider.Info,
) {
  if (!provider?.settings) return
  const providerPkgOwner = packageOwner(provider.package)
  const { omit, patch } = omittedKeys({
    providerSettings: provider.settings,
    canonicalSettings: canonical?.settings,
    sources: [provider.canonical ?? provider.id, providerPkgOwner],
    providerPkgOwner,
    specifier: specifier ?? provider.package,
    includeInheritOnly: true,
  })
  const base = omit.length === 0 ? provider.settings : Struct.omit(provider.settings, omit)
  return patch ? { ...base, ...patch } : base
}

export function foreignConnectionKeys(
  model: { readonly providerID: string; readonly canonical?: string },
  specifier: string | undefined,
) {
  return omittedKeys({
    providerSettings: undefined,
    canonicalSettings: undefined,
    sources: [model.canonical ?? model.providerID],
    providerPkgOwner: undefined,
    specifier,
    includeInheritOnly: false,
  }).omit
}

function omittedKeys(input: {
  readonly providerSettings: Provider.Settings | undefined
  readonly canonicalSettings: Provider.Settings | undefined
  readonly sources: readonly (string | undefined)[]
  readonly providerPkgOwner: string | undefined
  readonly specifier: string | undefined
  readonly includeInheritOnly: boolean
}) {
  const target = packageOwner(input.specifier)
  // Custom third-party packages own their constructor and request settings.
  if (!target) return { omit: [] as ConnectionKey[], patch: undefined }
  const omit: ConnectionKey[] = []
  let patch: Record<string, unknown> | undefined
  for (const id of new Set(input.sources)) {
    if (!isSourceID(id)) continue
    const rules: readonly Rule<ConnectionKey>[] = CONNECTION_SETTINGS[id]
    for (const rule of rules) {
      if (rule.inheritOnly && !input.includeInheritOnly) continue
      if (rule.owners.includes(target)) continue
      if (rule.gatewayOption && input.providerPkgOwner !== id) {
        // The alias itself switched to a non-gateway package: subtract values inherited from the canonical source
        // (including deep-merged nested keys on `metadata`), keeping gateway-option names set explicitly on the alias.
        for (const key of rule.keys) {
          if (input.canonicalSettings === undefined || !Object.hasOwn(input.canonicalSettings, key)) continue
          const current = input.providerSettings?.[key]
          const inherited = input.canonicalSettings[key]
          if (isDeepStrictEqual(current, inherited)) {
            omit.push(key)
          } else if (isRecord(current) && isRecord(inherited)) {
            const entries = Object.entries(current).filter(
              ([subkey, value]) => !Object.hasOwn(inherited, subkey) || !isDeepStrictEqual(value, inherited[subkey]),
            )
            if (entries.length === 0) omit.push(key)
            else if (entries.length !== Object.keys(current).length) {
              patch ??= {}
              patch[key] = Object.fromEntries(entries)
            }
          }
        }
        continue
      }
      omit.push(...rule.keys)
    }
  }
  return { omit, patch }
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
