<script setup lang="ts">
import { computed, ref } from 'vue'
import {
  cloneData,
  csrToggleFields,
  defaultDiffRunnerConfig,
  defaultMulticoreSyncConfig,
  normalizeExperiment,
  type CoverageMode,
  type ExperimentConfig,
  type FloatExtension,
  type IsaBase,
  type IsaProfileSummary,
  type PluginSummary,
} from '../model'

type AlignmentMode = 'aligned' | 'unalign'

interface CoreCompatibilityEntry {
  coreId: string
  compatible: boolean
  reason: string | null
  profile: IsaProfileSummary | null
}

interface DiffSpikeExtensionSummary {
  coreId: string
  extensions: string[]
}

interface CapabilityPlan {
  canRun: boolean
  spikeReason: string | null
  coreEntries: CoreCompatibilityEntry[]
  compatibleCoreIds: string[]
  incompatibleSelected: Array<{ coreId: string; reason: string }>
  effectiveCoreIds: string[]
  commonExtensions: string[]
  perCoreExtensions: DiffSpikeExtensionSummary[]
  unsupportedConfiguredExtensions: string[]
}

const props = withDefaults(
  defineProps<{
    draft: ExperimentConfig
    plugins: PluginSummary[]
    runnerScope: 'diff' | 'diff-spike'
    coreSelectionLabel?: string
  }>(),
  {
    coreSelectionLabel: '目标 Core',
  },
)

const emit = defineEmits<{
  update: [draft: ExperimentConfig]
}>()

const newExtensionKey = ref('')
const newExtensionValue = ref(20)

const normalizedDraft = computed(() => normalizeExperiment(props.draft))
const hartConfig = computed(() => normalizedDraft.value.testcase_config.hart_config)
const randomConfig = computed(() => normalizedDraft.value.testcase_config.random_config)
const capabilityPlan = computed(() => computeCapabilityPlan(normalizedDraft.value))
const addableExtensions = computed(() => {
  const configured = new Set(Object.keys(normalizedDraft.value.testcase_config.extension_counts))
  return capabilityPlan.value.commonExtensions.filter((extension) => !configured.has(extension))
})

function generateSeed() {
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    return crypto.getRandomValues(new Uint32Array(1))[0]
  }
  return Math.floor(Math.random() * 0xffff_ffff)
}

function mutate(mutator: (next: ExperimentConfig) => void) {
  const next = normalizeExperiment(cloneData(props.draft))
  mutator(next)
  emit('update', next)
}

function readOptionalNumber(event: Event): number | null {
  const value = (event.target as HTMLInputElement).value
  return value === '' ? null : Number(value)
}

function readOptionalUndefinedNumber(event: Event): number | undefined {
  const value = (event.target as HTMLInputElement).value
  return value === '' ? undefined : Number(value)
}

function readRangeValue(event: Event): number {
  return Number((event.target as HTMLInputElement).value)
}

function readSelectedValues(event: Event) {
  return Array.from((event.target as HTMLSelectElement).selectedOptions).map((option) => option.value)
}

function setHartKind(value: 'single' | 'multi') {
  mutate((next) => {
    next.testcase_config.hart_config =
      value === 'multi'
        ? { kind: 'multi', hart_count: 2, sync: defaultMulticoreSyncConfig() }
        : { kind: 'single' }
  })
}

function updateExtensionCount(extension: string, count: number) {
  mutate((next) => {
    next.testcase_config.extension_counts[extension] = count
  })
}

function removeExtension(extension: string) {
  mutate((next) => {
    delete next.testcase_config.extension_counts[extension]
  })
}

function addExtension() {
  const key = newExtensionKey.value.trim()
  if (!key) return
  mutate((next) => {
    next.testcase_config.extension_counts[key] = newExtensionValue.value
  })
  newExtensionKey.value = ''
  newExtensionValue.value = 20
}

function setRunnerNumber(
  field:
    | 'max_cases'
    | 'max_reduction_rounds'
    | 'history_dependent_diff_min_test_instructions',
  event: Event,
) {
  const value = readOptionalUndefinedNumber(event)
  mutate((next) => {
    if (props.runnerScope === 'diff') {
      next.runner.diff ||= defaultDiffRunnerConfig()
      if (value !== undefined) next.runner.diff[field] = value
    } else {
      next.runner.diff_spike ||= defaultDiffRunnerConfig()
      if (value !== undefined) next.runner.diff_spike[field] = value
    }
  })
}

function isaProfileFor(plugin: PluginSummary, isaBase: IsaBase) {
  return isaBase === 'Rv32' ? plugin.metadata.rv32 : plugin.metadata.rv64
}

function maxFloatRank(value: string) {
  const normalized = value.toLowerCase()
  if (normalized === 'fd') return 2
  if (normalized === 'f') return 1
  return 0
}

function requestedFloatRank(value: FloatExtension) {
  if (value === 'fd') return 2
  if (value === 'f') return 1
  return 0
}

function profileSupportsFloat(profile: IsaProfileSummary, requested: FloatExtension) {
  return requestedFloatRank(requested) <= maxFloatRank(profile.max_float_extension)
}

function compatibilityReasonForDraft(
  plugin: PluginSummary | undefined,
  draft: ExperimentConfig,
): string | null {
  if (!plugin) {
    return '插件未发现'
  }
  const profile = isaProfileFor(plugin, draft.testcase_config.isa_base)
  if (!profile.supported) {
    return `不支持 ${draft.testcase_config.isa_base.toUpperCase()}`
  }
  const requestedHartCount =
    draft.testcase_config.hart_config.kind === 'multi'
      ? draft.testcase_config.hart_config.hart_count
      : 1
  if (requestedHartCount > profile.max_hart_count) {
    return `最多支持 ${profile.max_hart_count} 个 hart，当前请求 ${requestedHartCount} 个`
  }
  if (!profile.coverage_modes.includes(draft.reporting.coverage_collection)) {
    return `不支持 coverage ${draft.reporting.coverage_collection}`
  }
  if (draft.testcase_config.unaligned_access_required) {
    if (!profile.unaligned_access) {
      return '不支持 unalign（允许非对齐访问）'
    }
  } else if (!profile.aligned_access) {
    return '不支持 align（只对齐访问）'
  }
  if (!profileSupportsFloat(profile, draft.testcase_config.float_extension)) {
    return `不支持浮点扩展 ${draft.testcase_config.float_extension}`
  }
  return null
}

function sortExtensions(values: string[]) {
  return [...values].sort((left, right) => left.localeCompare(right, 'zh-CN', { numeric: true }))
}

function intersectExtensions(lists: string[][]) {
  if (lists.length === 0) return []
  let current = [...lists[0]]
  for (const values of lists.slice(1)) {
    const allowed = new Set(values)
    current = current.filter((value) => allowed.has(value))
  }
  return current
}

function filterExtensionsForFloatMode(values: string[], floatExtension: FloatExtension) {
  function isFloatRelated(name: string) {
    return (
      ['f', 'd', 'q', 'zfa', 'zcf', 'zcd'].includes(name) ||
      name.startsWith('zfh') ||
      name.endsWith('inx')
    )
  }

  return values.filter((value) => {
    const name = value.toLowerCase()
    if (floatExtension === 'fd') return true
    if (floatExtension === 'f') {
      return !['d', 'q', 'zcd'].includes(name) && !name.endsWith('dinx') && !name.startsWith('zfh')
    }
    return !isFloatRelated(name)
  })
}

function extensionsForCore(plugin: PluginSummary | undefined, isaBase: IsaBase) {
  if (!plugin) return []
  return isaBase === 'Rv32' ? plugin.metadata.rv32.extensions : plugin.metadata.rv64.extensions
}

function configuredTargetCoreIds(draft: ExperimentConfig) {
  const ids = Array.from(new Set(draft.cores.selected.map((value) => value.trim()).filter(Boolean)))
  return props.runnerScope === 'diff-spike' ? ids.filter((value) => value !== 'spike') : ids
}

function availableTargetPlugins() {
  return props.runnerScope === 'diff-spike'
    ? props.plugins.filter((plugin) => plugin.core_id !== 'spike')
    : props.plugins
}

function computeCapabilityPlan(draft: ExperimentConfig): CapabilityPlan {
  const targetPlugins = availableTargetPlugins()
  const spikePlugin = props.plugins.find((plugin) => plugin.core_id === 'spike')
  const spikeReason =
    props.runnerScope === 'diff-spike'
      ? compatibilityReasonForDraft(spikePlugin, draft) ??
        (!spikePlugin ? '参考核心 spike 未发现' : null)
      : null

  const coreEntries = targetPlugins.map((plugin) => {
    const reason = spikeReason ?? compatibilityReasonForDraft(plugin, draft)
    return {
      coreId: plugin.core_id,
      compatible: !reason,
      reason,
      profile: isaProfileFor(plugin, draft.testcase_config.isa_base),
    }
  })
  const compatibleCoreIds = coreEntries.filter((entry) => entry.compatible).map((entry) => entry.coreId)
  const selectedCoreIds = configuredTargetCoreIds(draft)
  const incompatibleSelected = selectedCoreIds
    .map((coreId) => {
      const entry = coreEntries.find((candidate) => candidate.coreId === coreId)
      if (entry && entry.compatible) return null
      if (entry) {
        return { coreId, reason: entry.reason ?? '当前配置不兼容' }
      }
      if (props.runnerScope === 'diff-spike' && coreId === 'spike') {
        return { coreId, reason: '参考核心 spike 由系统固定，不要在目标核心里重复选择' }
      }
      return { coreId, reason: '插件未发现' }
    })
    .filter((entry): entry is { coreId: string; reason: string } => !!entry)
  const compatibleSelected = selectedCoreIds.filter((coreId) =>
    coreEntries.some((entry) => entry.coreId === coreId && entry.compatible),
  )
  const explicitSelection = selectedCoreIds.length > 0
  const canRun =
    props.runnerScope === 'diff'
      ? explicitSelection
        ? incompatibleSelected.length === 0 && compatibleSelected.length > 0
        : compatibleCoreIds.length > 0
      : !spikeReason && (explicitSelection ? compatibleSelected.length > 0 : compatibleCoreIds.length > 0)
  const effectiveCoreIds =
    props.runnerScope === 'diff'
      ? canRun
        ? explicitSelection
          ? compatibleSelected
          : compatibleCoreIds
        : []
      : !spikeReason
        ? explicitSelection
          ? compatibleSelected
          : compatibleCoreIds
        : []

  const currentIsa = draft.testcase_config.isa_base
  const perCoreExtensions =
    props.runnerScope === 'diff-spike'
      ? effectiveCoreIds.map((coreId) => {
          const target = props.plugins.find((plugin) => plugin.core_id === coreId)
          const values = filterExtensionsForFloatMode(
            intersectExtensions([
              extensionsForCore(target, currentIsa),
              extensionsForCore(spikePlugin, currentIsa),
            ]),
            draft.testcase_config.float_extension,
          )
          return { coreId, extensions: sortExtensions(values) }
        })
      : []
  const commonExtensions =
    props.runnerScope === 'diff'
      ? sortExtensions(
          filterExtensionsForFloatMode(
            intersectExtensions(
              effectiveCoreIds.map((coreId) =>
                extensionsForCore(
                  props.plugins.find((plugin) => plugin.core_id === coreId),
                  currentIsa,
                ),
              ),
            ),
            draft.testcase_config.float_extension,
          ),
        )
      : sortExtensions(intersectExtensions(perCoreExtensions.map((entry) => entry.extensions)))
  const unsupportedConfiguredExtensions = Object.keys(draft.testcase_config.extension_counts)
    .filter((extension) => !commonExtensions.includes(extension))
    .sort((left, right) => left.localeCompare(right, 'zh-CN', { numeric: true }))

  return {
    canRun,
    spikeReason,
    coreEntries,
    compatibleCoreIds,
    incompatibleSelected,
    effectiveCoreIds,
    commonExtensions,
    perCoreExtensions,
    unsupportedConfiguredExtensions,
  }
}

function isDraftRunnableWith(mutator: (next: ExperimentConfig) => void) {
  if (props.plugins.length === 0) return true
  const next = normalizeExperiment(cloneData(props.draft))
  mutator(next)
  return computeCapabilityPlan(next).canRun
}

const isaBaseOptions = computed(() => [
  {
    value: 'Rv32' as IsaBase,
    label: 'RV32',
    disabled:
      normalizedDraft.value.testcase_config.isa_base !== 'Rv32' &&
      !isDraftRunnableWith((next) => {
        next.testcase_config.isa_base = 'Rv32'
      }),
  },
  {
    value: 'Rv64' as IsaBase,
    label: 'RV64',
    disabled:
      normalizedDraft.value.testcase_config.isa_base !== 'Rv64' &&
      !isDraftRunnableWith((next) => {
        next.testcase_config.isa_base = 'Rv64'
      }),
  },
])

const floatExtensionOptions = computed(() => [
  {
    value: 'none' as FloatExtension,
    label: 'none',
    disabled:
      normalizedDraft.value.testcase_config.float_extension !== 'none' &&
      !isDraftRunnableWith((next) => {
        next.testcase_config.float_extension = 'none'
      }),
  },
  {
    value: 'f' as FloatExtension,
    label: 'f',
    disabled:
      normalizedDraft.value.testcase_config.float_extension !== 'f' &&
      !isDraftRunnableWith((next) => {
        next.testcase_config.float_extension = 'f'
      }),
  },
  {
    value: 'fd' as FloatExtension,
    label: 'fd',
    disabled:
      normalizedDraft.value.testcase_config.float_extension !== 'fd' &&
      !isDraftRunnableWith((next) => {
        next.testcase_config.float_extension = 'fd'
      }),
  },
])

const hartModeOptions = computed(() => [
  {
    value: 'single' as const,
    label: '单核',
    disabled:
      hartConfig.value.kind !== 'single' &&
      !isDraftRunnableWith((next) => {
        next.testcase_config.hart_config = { kind: 'single' }
      }),
  },
  {
    value: 'multi' as const,
    label: '多核',
    disabled:
      hartConfig.value.kind !== 'multi' &&
      !isDraftRunnableWith((next) => {
        next.testcase_config.hart_config = {
          kind: 'multi',
          hart_count: 2,
          sync: defaultMulticoreSyncConfig(),
        }
      }),
  },
])

const alignmentOptions = computed(() => [
  {
    value: 'aligned' as AlignmentMode,
    label: 'align（只对齐访问）',
    disabled:
      normalizedDraft.value.testcase_config.unaligned_access_required !== false &&
      !isDraftRunnableWith((next) => {
        next.testcase_config.unaligned_access_required = false
      }),
  },
  {
    value: 'unalign' as AlignmentMode,
    label: 'unalign（允许非对齐访问）',
    disabled:
      normalizedDraft.value.testcase_config.unaligned_access_required !== true &&
      !isDraftRunnableWith((next) => {
        next.testcase_config.unaligned_access_required = true
      }),
  },
])

const coverageOptions = computed(() => [
  {
    value: 'off' as CoverageMode,
    label: 'off',
    disabled:
      normalizedDraft.value.reporting.coverage_collection !== 'off' &&
      !isDraftRunnableWith((next) => {
        next.reporting.coverage_collection = 'off'
      }),
  },
  {
    value: 'light' as CoverageMode,
    label: 'light',
    disabled:
      normalizedDraft.value.reporting.coverage_collection !== 'light' &&
      !isDraftRunnableWith((next) => {
        next.reporting.coverage_collection = 'light'
      }),
  },
  {
    value: 'full' as CoverageMode,
    label: 'full',
    disabled:
      normalizedDraft.value.reporting.coverage_collection !== 'full' &&
      !isDraftRunnableWith((next) => {
        next.reporting.coverage_collection = 'full'
      }),
  },
])
</script>

<template>
  <div class="editor-stack">
    <details class="details-block" open>
      <summary>
        <strong>Testcase / 基本工作负载</strong>
      </summary>
      <div class="details-content">
        <div class="form-grid">
          <label>
            <span>ISA Base</span>
            <select
              :value="normalizedDraft.testcase_config.isa_base"
              @change="mutate((next) => { next.testcase_config.isa_base = ($event.target as HTMLSelectElement).value as IsaBase })"
            >
              <option
                v-for="option in isaBaseOptions"
                :key="option.value"
                :value="option.value"
                :disabled="option.disabled"
              >
                {{ option.label }}
              </option>
            </select>
          </label>
          <label>
            <span>浮点扩展</span>
            <select
              :value="normalizedDraft.testcase_config.float_extension"
              @change="mutate((next) => { next.testcase_config.float_extension = ($event.target as HTMLSelectElement).value as FloatExtension })"
            >
              <option
                v-for="option in floatExtensionOptions"
                :key="option.value"
                :value="option.value"
                :disabled="option.disabled"
              >
                {{ option.label }}
              </option>
            </select>
          </label>
          <label>
            <span>Hart 模式</span>
            <select :value="hartConfig.kind" @change="setHartKind(($event.target as HTMLSelectElement).value as 'single' | 'multi')">
              <option
                v-for="option in hartModeOptions"
                :key="option.value"
                :value="option.value"
                :disabled="option.disabled"
              >
                {{ option.label }}
              </option>
            </select>
          </label>
          <label v-if="hartConfig.kind === 'multi'">
            <span>Hart 数量</span>
            <input
              type="number"
              min="2"
              max="64"
              step="1"
              :value="hartConfig.hart_count"
              @input="mutate((next) => { if (next.testcase_config.hart_config.kind === 'multi') next.testcase_config.hart_config.hart_count = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>Testcase Seed</span>
            <div class="input-action-row">
              <input
                type="number"
                :value="normalizedDraft.testcase_config.seed ?? ''"
                @input="mutate((next) => { next.testcase_config.seed = readOptionalNumber($event) })"
              />
              <button
                class="tool-button compact-button"
                type="button"
                @click="mutate((next) => { next.testcase_config.seed = generateSeed() })"
              >
                生成
              </button>
            </div>
          </label>
          <label>
            <span>内存大小</span>
            <input
              type="number"
              min="1"
              :value="normalizedDraft.testcase_config.mem_size"
              @input="mutate((next) => { next.testcase_config.mem_size = Math.max(1, readRangeValue($event)) })"
            />
          </label>
          <label>
            <span>访存对齐模式</span>
            <select
              :value="normalizedDraft.testcase_config.unaligned_access_required ? 'unalign' : 'aligned'"
              @change="mutate((next) => { const value = ($event.target as HTMLSelectElement).value; next.testcase_config.unaligned_access_required = value === 'unalign' })"
            >
              <option
                v-for="option in alignmentOptions"
                :key="option.value"
                :value="option.value"
                :disabled="option.disabled"
              >
                {{ option.label }}
              </option>
            </select>
          </label>

          <div class="wide-field">
            <span class="field-label">扩展计数</span>
            <div v-if="capabilityPlan.commonExtensions.length" class="chip-row" style="margin-bottom: 10px">
              <span class="chip info">当前可配置扩展</span>
              <span v-for="extension in capabilityPlan.commonExtensions" :key="extension" class="chip muted">
                {{ extension }}
              </span>
            </div>
            <div v-else class="alert info" style="margin-bottom: 12px">
              <strong>当前核心组合没有共同可配置扩展。</strong>
            </div>
            <div class="extension-editor">
              <div
                v-for="[extension, count] in Object.entries(normalizedDraft.testcase_config.extension_counts).sort(([left], [right]) => left.localeCompare(right))"
                :key="extension"
                class="extension-row"
              >
                <div class="extension-name-stack">
                  <span class="extension-name">{{ extension }}</span>
                  <span
                    v-if="capabilityPlan.unsupportedConfiguredExtensions.includes(extension)"
                    class="chip warn"
                  >
                    当前核心组合不会使用
                  </span>
                </div>
                <input
                  type="number"
                  min="0"
                  :value="count"
                  @input="updateExtensionCount(extension, readRangeValue($event))"
                />
                <button class="tool-button compact-button" @click="removeExtension(extension)">删除</button>
              </div>
              <div class="extension-row add-row">
                <select v-model="newExtensionKey">
                  <option value="">选择扩展</option>
                  <option v-for="extension in addableExtensions" :key="extension" :value="extension">
                    {{ extension }}
                  </option>
                </select>
                <input v-model.number="newExtensionValue" type="number" min="0" />
                <button class="tool-button compact-button" :disabled="!newExtensionKey" @click="addExtension">添加</button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </details>

    <details class="details-block" open>
      <summary>
        <strong>Random 生成参数</strong>
      </summary>
      <div class="details-content">
        <div class="form-grid">
          <label>
            <span>边界值概率</span>
            <input
              type="number"
              min="0"
              max="1"
              step="0.01"
              :value="randomConfig.edge_case_probability"
              @input="mutate((next) => { next.testcase_config.random_config.edge_case_probability = Number(($event.target as HTMLInputElement).value) })"
            />
          </label>
          <label class="checkbox-field">
            <span>fflags 回读</span>
            <input
              type="checkbox"
              :checked="randomConfig.append_fflags_readback"
              @change="mutate((next) => { next.testcase_config.random_config.append_fflags_readback = ($event.target as HTMLInputElement).checked })"
            />
          </label>
          <label>
            <span>访存基地址最小值</span>
            <input
              type="number"
              :value="randomConfig.memory_access_config.memory_base_address_range[0]"
              @input="mutate((next) => { next.testcase_config.random_config.memory_access_config.memory_base_address_range[0] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>访存基地址最大值</span>
            <input
              type="number"
              :value="randomConfig.memory_access_config.memory_base_address_range[1]"
              @input="mutate((next) => { next.testcase_config.random_config.memory_access_config.memory_base_address_range[1] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>访存偏移最小值</span>
            <input
              type="number"
              :value="randomConfig.memory_access_config.memory_offset_immediate_range[0]"
              @input="mutate((next) => { next.testcase_config.random_config.memory_access_config.memory_offset_immediate_range[0] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>访存偏移最大值</span>
            <input
              type="number"
              :value="randomConfig.memory_access_config.memory_offset_immediate_range[1]"
              @input="mutate((next) => { next.testcase_config.random_config.memory_access_config.memory_offset_immediate_range[1] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>访存基址寄存器最小值</span>
            <input
              type="number"
              min="0"
              max="31"
              :value="randomConfig.memory_access_config.memory_base_register_number_range[0]"
              @input="mutate((next) => { next.testcase_config.random_config.memory_access_config.memory_base_register_number_range[0] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>访存基址寄存器最大值</span>
            <input
              type="number"
              min="0"
              max="31"
              :value="randomConfig.memory_access_config.memory_base_register_number_range[1]"
              @input="mutate((next) => { next.testcase_config.random_config.memory_access_config.memory_base_register_number_range[1] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>整数寄存器最小值</span>
            <input
              type="number"
              min="0"
              max="31"
              :value="randomConfig.register_operand_config.integer_register_number_range[0]"
              @input="mutate((next) => { next.testcase_config.random_config.register_operand_config.integer_register_number_range[0] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>整数寄存器最大值</span>
            <input
              type="number"
              min="0"
              max="31"
              :value="randomConfig.register_operand_config.integer_register_number_range[1]"
              @input="mutate((next) => { next.testcase_config.random_config.register_operand_config.integer_register_number_range[1] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>浮点寄存器最小值</span>
            <input
              type="number"
              min="0"
              max="31"
              :value="randomConfig.register_operand_config.floating_point_register_number_range[0]"
              @input="mutate((next) => { next.testcase_config.random_config.register_operand_config.floating_point_register_number_range[0] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>浮点寄存器最大值</span>
            <input
              type="number"
              min="0"
              max="31"
              :value="randomConfig.register_operand_config.floating_point_register_number_range[1]"
              @input="mutate((next) => { next.testcase_config.random_config.register_operand_config.floating_point_register_number_range[1] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>向量寄存器最小值</span>
            <input
              type="number"
              min="0"
              max="31"
              :value="randomConfig.register_operand_config.vector_register_number_range[0]"
              @input="mutate((next) => { next.testcase_config.random_config.register_operand_config.vector_register_number_range[0] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>向量寄存器最大值</span>
            <input
              type="number"
              min="0"
              max="31"
              :value="randomConfig.register_operand_config.vector_register_number_range[1]"
              @input="mutate((next) => { next.testcase_config.random_config.register_operand_config.vector_register_number_range[1] = readRangeValue($event) })"
            />
          </label>

          <div class="wide-field">
            <span class="field-label">CSR 采样开关</span>
            <div class="checkbox-grid">
              <label v-for="field in csrToggleFields" :key="field.key" class="checkbox-chip">
                <input
                  type="checkbox"
                  :checked="randomConfig.csr_selection_config[field.key]"
                  @change="mutate((next) => { next.testcase_config.random_config.csr_selection_config[field.key] = ($event.target as HTMLInputElement).checked })"
                />
                <span>{{ field.label }}</span>
              </label>
            </div>
          </div>
        </div>
      </div>
    </details>

    <details class="details-block" open>
      <summary>
        <strong>多 Hart 交互参数</strong>
      </summary>
      <div v-if="hartConfig.kind === 'multi'" class="details-content">
        <div class="form-grid">
          <div class="wide-field">
            <span class="field-label">Hart 交互图</span>
            <div class="checkbox-grid">
              <label
                v-for="graph in ['Ring', 'Star', 'AllPairs', 'RandomConnected'] as const"
                :key="graph"
                class="checkbox-chip"
              >
                <input
                  type="checkbox"
                  :checked="hartConfig.sync.interaction_graphs.includes(graph)"
                  @change="mutate((next) => {
                    if (next.testcase_config.hart_config.kind !== 'multi') return
                    const enabled = ($event.target as HTMLInputElement).checked
                    const graphs = next.testcase_config.hart_config.sync.interaction_graphs
                    next.testcase_config.hart_config.sync.interaction_graphs = enabled
                      ? [...new Set([...graphs, graph])]
                      : graphs.filter((candidate) => candidate !== graph)
                  })"
                />
                <span>{{ graph }}</span>
              </label>
            </div>
          </div>
          <label>
            <span>交互槽比例</span>
            <input
              type="number"
              min="0"
              max="1"
              step="0.01"
              :value="hartConfig.sync.interaction_slot_ratio"
              @input="mutate((next) => { if (next.testcase_config.hart_config.kind === 'multi') next.testcase_config.hart_config.sync.interaction_slot_ratio = Number(($event.target as HTMLInputElement).value) })"
            />
          </label>
          <label>
            <span>共享地址比例</span>
            <input
              type="number"
              min="0"
              max="1"
              step="0.01"
              :value="hartConfig.sync.shared_address_ratio"
              @input="mutate((next) => { if (next.testcase_config.hart_config.kind === 'multi') next.testcase_config.hart_config.sync.shared_address_ratio = Number(($event.target as HTMLInputElement).value) })"
            />
          </label>
          <label>
            <span>独立块最小长度</span>
            <input
              type="number"
              min="1"
              :value="hartConfig.sync.independent_block_len_range[0]"
              @input="mutate((next) => { if (next.testcase_config.hart_config.kind === 'multi') next.testcase_config.hart_config.sync.independent_block_len_range[0] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>独立块最大长度</span>
            <input
              type="number"
              min="1"
              :value="hartConfig.sync.independent_block_len_range[1]"
              @input="mutate((next) => { if (next.testcase_config.hart_config.kind === 'multi') next.testcase_config.hart_config.sync.independent_block_len_range[1] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>交互块最小长度</span>
            <input
              type="number"
              min="1"
              :value="hartConfig.sync.interaction_block_len_range[0]"
              @input="mutate((next) => { if (next.testcase_config.hart_config.kind === 'multi') next.testcase_config.hart_config.sync.interaction_block_len_range[0] = readRangeValue($event) })"
            />
          </label>
          <label>
            <span>交互块最大长度</span>
            <input
              type="number"
              min="1"
              :value="hartConfig.sync.interaction_block_len_range[1]"
              @input="mutate((next) => { if (next.testcase_config.hart_config.kind === 'multi') next.testcase_config.hart_config.sync.interaction_block_len_range[1] = readRangeValue($event) })"
            />
          </label>
          <label class="checkbox-field wide-field">
            <span>聚焦交互序列</span>
            <input
              type="checkbox"
              :checked="hartConfig.sync.prefer_focused_sequences"
              @change="mutate((next) => { if (next.testcase_config.hart_config.kind === 'multi') next.testcase_config.hart_config.sync.prefer_focused_sequences = ($event.target as HTMLInputElement).checked })"
            />
          </label>
        </div>
      </div>
      <div v-else class="alert info">
        <strong>当前是单核 workload。</strong>
        <p>切换成多核后，这里的交互参数才会生效。</p>
      </div>
    </details>

    <details class="details-block" open>
      <summary>
        <strong>{{ props.runnerScope === 'diff' ? 'Diff Runner' : 'Diff Spike Runner' }}</strong>
      </summary>
      <div class="details-content">
        <div class="form-grid">
          <label>
            <span>Runner Seed</span>
            <div class="input-action-row">
              <input
                type="number"
                :value="normalizedDraft.runner.seed ?? ''"
                @input="mutate((next) => { next.runner.seed = readOptionalNumber($event) })"
              />
              <button
                class="tool-button compact-button"
                type="button"
                @click="mutate((next) => { next.runner.seed = generateSeed() })"
              >
                生成
              </button>
            </div>
          </label>
          <label>
            <span>Max Cases</span>
            <input
              type="number"
              min="1"
              :value="props.runnerScope === 'diff' ? normalizedDraft.runner.diff?.max_cases ?? '' : normalizedDraft.runner.diff_spike?.max_cases ?? ''"
              @input="setRunnerNumber('max_cases', $event)"
            />
          </label>
          <label>
            <span>Max Reduction Rounds</span>
            <input
              type="number"
              min="1"
              :value="props.runnerScope === 'diff' ? normalizedDraft.runner.diff?.max_reduction_rounds ?? '' : normalizedDraft.runner.diff_spike?.max_reduction_rounds ?? ''"
              @input="setRunnerNumber('max_reduction_rounds', $event)"
            />
          </label>
          <label>
            <span>History-Dependent Diff Min Test Instructions</span>
            <input
              type="number"
              min="1"
              :value="props.runnerScope === 'diff' ? normalizedDraft.runner.diff?.history_dependent_diff_min_test_instructions ?? '' : normalizedDraft.runner.diff_spike?.history_dependent_diff_min_test_instructions ?? ''"
              @input="setRunnerNumber('history_dependent_diff_min_test_instructions', $event)"
            />
          </label>
        </div>
      </div>
    </details>

    <details class="details-block" open>
      <summary>
        <strong>Reporting</strong>
      </summary>
      <div class="details-content">
        <div class="form-grid">
          <label>
            <span>Coverage 模式</span>
            <select
              :value="normalizedDraft.reporting.coverage_collection"
              @change="mutate((next) => { next.reporting.coverage_collection = ($event.target as HTMLSelectElement).value as CoverageMode })"
            >
              <option
                v-for="option in coverageOptions"
                :key="option.value"
                :value="option.value"
                :disabled="option.disabled"
              >
                {{ option.label }}
              </option>
            </select>
          </label>
          <div class="wide-field">
            <span class="field-label">结果与清理开关</span>
            <div class="checkbox-grid">
              <label class="checkbox-chip">
                <input
                  type="checkbox"
                  :checked="normalizedDraft.reporting.emit_execution_json"
                  @change="mutate((next) => { next.reporting.emit_execution_json = ($event.target as HTMLInputElement).checked })"
                />
                <span>输出 execution JSON</span>
              </label>
              <label class="checkbox-chip">
                <input
                  type="checkbox"
                  :checked="normalizedDraft.reporting.emit_execution_markdown"
                  @change="mutate((next) => { next.reporting.emit_execution_markdown = ($event.target as HTMLInputElement).checked })"
                />
                <span>输出 execution Markdown</span>
              </label>
              <label class="checkbox-chip">
                <input
                  type="checkbox"
                  :checked="normalizedDraft.reporting.delete_successful_pass_artifacts"
                  @change="mutate((next) => { next.reporting.delete_successful_pass_artifacts = ($event.target as HTMLInputElement).checked })"
                />
                <span>删除成功 pass 产物</span>
              </label>
              <label class="checkbox-chip">
                <input
                  type="checkbox"
                  :checked="normalizedDraft.reporting.delete_successful_run_artifacts"
                  @change="mutate((next) => { next.reporting.delete_successful_run_artifacts = ($event.target as HTMLInputElement).checked })"
                />
                <span>删除成功 run 产物</span>
              </label>
              <label class="checkbox-chip">
                <input
                  type="checkbox"
                  :checked="normalizedDraft.reporting.dedup.enabled"
                  @change="mutate((next) => { next.reporting.dedup.enabled = ($event.target as HTMLInputElement).checked })"
                />
                <span>启用 diff 去重</span>
              </label>
            </div>
          </div>
        </div>
      </div>
    </details>

    <details class="details-block" open>
      <summary>
        <strong>Core 选择</strong>
      </summary>
      <div class="details-content">
        <div class="summary-list compact-summary-list">
          <div class="summary-item">
            <span>{{ props.runnerScope === 'diff-spike' ? '兼容目标核心' : '兼容核心' }}</span>
            <strong>{{ capabilityPlan.compatibleCoreIds.length }}</strong>
          </div>
          <div class="summary-item">
            <span>当前可运行</span>
            <strong>{{ capabilityPlan.canRun ? '是' : '否' }}</strong>
          </div>
        </div>

        <div v-if="capabilityPlan.spikeReason" class="alert error">
          <strong>spike 与当前 workload 不兼容</strong>
          <p>{{ capabilityPlan.spikeReason }}</p>
        </div>

        <div v-if="capabilityPlan.incompatibleSelected.length" :class="props.runnerScope === 'diff' ? 'alert error' : 'alert info'">
          <strong>
            {{ props.runnerScope === 'diff' ? '当前选中的核心里有不兼容项' : '当前选中的目标核心里有会被跳过的项' }}
          </strong>
          <p v-for="entry in capabilityPlan.incompatibleSelected" :key="entry.coreId">
            {{ entry.coreId }}：{{ entry.reason }}
          </p>
        </div>

        <div class="form-grid">
          <label class="wide-field">
            <span>{{ props.coreSelectionLabel }}</span>
            <select
              multiple
              :value="normalizedDraft.cores.selected"
              @change="mutate((next) => { next.cores.selected = readSelectedValues($event) })"
            >
              <option
                v-for="entry in capabilityPlan.coreEntries"
                :key="entry.coreId"
                :value="entry.coreId"
                :disabled="!entry.compatible"
              >
                {{ entry.compatible ? entry.coreId : `${entry.coreId} · ${entry.reason}` }}
              </option>
            </select>
          </label>
          <label>
            <span>最大并发核心数</span>
            <input
              type="number"
              min="1"
              :value="normalizedDraft.cores.concurrency"
              @input="mutate((next) => { next.cores.concurrency = Math.max(1, readRangeValue($event)) })"
            />
          </label>
          <label>
            <span>执行超时（秒）</span>
            <input
              type="number"
              min="1"
              :value="normalizedDraft.cores.execution_timeout_seconds"
              @input="mutate((next) => { next.cores.execution_timeout_seconds = Math.max(1, readRangeValue($event)) })"
            />
          </label>
        </div>

        <div class="details-stack">
          <div>
            <div class="field-label">{{ props.runnerScope === 'diff' ? '共同实际扩展' : '共同可配置扩展' }}</div>
            <div v-if="capabilityPlan.commonExtensions.length" class="chip-row" style="margin-top: 8px">
              <span v-for="extension in capabilityPlan.commonExtensions" :key="extension" class="chip info">
                {{ extension }}
              </span>
            </div>
            <div v-else class="empty-box" style="margin-top: 8px">
              当前没有可用的共同扩展
            </div>
          </div>

          <div v-if="props.runnerScope === 'diff-spike'">
            <div class="field-label">各目标核心实际扩展（与 spike 取交集）</div>
            <div v-if="capabilityPlan.perCoreExtensions.length" class="summary-list" style="margin-top: 8px">
              <div
                v-for="entry in capabilityPlan.perCoreExtensions"
                :key="entry.coreId"
                class="summary-item wide-summary-item"
              >
                <span>{{ entry.coreId }}</span>
                <div class="chip-row">
                  <span v-for="extension in entry.extensions" :key="`${entry.coreId}-${extension}`" class="chip muted">
                    {{ extension }}
                  </span>
                </div>
              </div>
            </div>
            <div v-else class="empty-box" style="margin-top: 8px">
              当前没有可展示的目标核心扩展交集
            </div>
          </div>
        </div>
      </div>
    </details>
  </div>
</template>
