import {
  ClusterOutlined,
  DatabaseOutlined,
  DeleteOutlined,
  EyeOutlined,
  FileSearchOutlined,
  LockOutlined,
  PlusOutlined,
  PlayCircleOutlined,
  QuestionCircleOutlined,
  ReloadOutlined,
  SaveOutlined,
  SettingOutlined,
} from '@ant-design/icons'
import {
  Alert,
  App as AntdApp,
  Badge,
  Button,
  Card,
  Checkbox,
  Collapse,
  Descriptions,
  Divider,
  Empty,
  Flex,
  Form,
  Input,
  InputNumber,
  Layout,
  Menu,
  Modal,
  Select,
  Space,
  Spin,
  Statistic,
  Table,
  Tag,
  Tabs,
  Tooltip,
  Typography,
} from 'antd'
import type { TableProps } from 'antd'
import { useEffect, useState, type ReactNode } from 'react'

const { Header, Sider, Content } = Layout
const { Paragraph, Text, Title } = Typography
const SERVICE_PASSWORD_STORAGE_KEY = 'riscv-fuzz-web-password'
const SERVICE_PASSWORD_HEADER = 'x-riscv-fuzz-password'

type PageKey = 'plugins' | 'configs' | 'run' | 'jobs' | 'results'
type CoverageMode = 'off' | 'light' | 'full'
type JobStatus = 'queued' | 'running' | 'passed' | 'failed' | 'cancelled'
type LegacyRunnerMode = 'replay' | 'diff' | 'diff_spike'
type RunKind = 'diff' | 'diff-spike' | 'replay'
type IsaBase = 'Rv32' | 'Rv64'
type FloatExtension = 'none' | 'f' | 'fd'
type PasswordUpdateMode = 'keep' | 'clear' | 'set'

type JsonValue = any
const JOB_POLL_INTERVAL_MS = 10_000
const RESULT_POLL_INTERVAL_MS = 10_000
const AUTO_LOAD_SECTION_DIFFERENCE_LIMIT = 32
const AUTO_LOAD_SECTION_OBSERVATION_LIMIT = 64
const AUTO_LOAD_SECTION_PROBE_LIST_LIMIT = 64

class ApiRequestError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiRequestError'
    this.status = status
  }
}

interface MemoryAccessConfig {
  memory_base_address_range: [number, number]
  memory_offset_immediate_range: [number, number]
  memory_base_register_number_range: [number, number]
}

interface RegisterOperandConfig {
  integer_register_number_range: [number, number]
  record_only_integer_register_number_range: [number, number]
  floating_point_register_number_range: [number, number]
  vector_register_number_range: [number, number]
}

interface CsrSelectionConfig {
  machine_csr_operands_enabled: boolean
  supervisor_csr_operands_enabled: boolean
  hypervisor_csr_operands_enabled: boolean
  virtual_supervisor_csr_operands_enabled: boolean
  rnmi_csr_operands_enabled: boolean
  floating_csr_operands_enabled: boolean
  vector_csr_operands_enabled: boolean
  debug_csr_operands_enabled: boolean
}

interface RandomConfig {
  memory_access_config: MemoryAccessConfig
  register_operand_config: RegisterOperandConfig
  append_fflags_readback: boolean
  csr_selection_config: CsrSelectionConfig
  edge_case_probability: number
}

interface MulticoreSyncConfig {
  interaction_graphs: ('Ring' | 'Star' | 'AllPairs' | 'RandomConnected')[]
  interaction_slot_ratio: number
  shared_address_ratio: number
  independent_block_len_range: [number, number]
  interaction_block_len_range: [number, number]
  prefer_focused_sequences: boolean
  address_topologies: ('SameAddress' | 'SameCacheLine' | 'DifferentCacheLine')[]
  correlated_register_slot_ratio: number
  coupled_target_rendezvous_ratio: number
  cross_hart_lr_sc_scenarios: (
    | 'ExternalStoreForcesFailure'
    | 'ExternalAmoForcesFailure'
    | 'ExternalStoreConditionalForcesFailure'
    | 'ExternalStoreWithinReservationSetForcesFailure'
    | 'ExternalAmoWithinReservationSetForcesFailure'
    | 'ExternalStoreConditionalWithinReservationSetForcesFailure'
  )[]
  cross_hart_lr_sc_pair_count: number
  lr_sc_reservation_set_strategy:
    | 'Unknown'
    | 'ExactAccess'
    | 'NaturallyAligned64Bytes'
    | 'NaturallyAligned128Bytes'
    | null
  poll_budget_range: [number, number]
}

type HartConfig =
  | { kind: 'single' }
  | { kind: 'multi'; hart_count: number; sync: MulticoreSyncConfig }

interface ReplayConfig {
  testcase_path: string
}

interface DiffRunnerConfig {
  max_cases: number
  max_reduction_rounds: number
  history_dependent_diff_min_test_instructions: number
}

interface ExperimentConfig {
  testcase_config: {
    isa_base: IsaBase
    seed: number | null
    mem_size: number
    float_extension: FloatExtension
    unaligned_access_required: boolean | null
    extension_counts: Record<string, number>
    random_config: RandomConfig
    hart_config: HartConfig
  }
  runner: {
    mode?: LegacyRunnerMode | null
    seed: number | null
    replay: ReplayConfig | null
    diff: DiffRunnerConfig | null
    diff_spike: DiffRunnerConfig | null
  }
  reporting: {
    coverage_collection: CoverageMode
    emit_execution_json: boolean
    emit_execution_markdown: boolean
    delete_successful_pass_artifacts: boolean
    delete_successful_run_artifacts: boolean
    dedup: {
      enabled: boolean
      database_path: string | null
    }
  }
  cores: {
    selected: string[]
    concurrency: number
    execution_timeout_seconds: number
  }
}

interface DiffRunApiConfig {
  testcase_config: ExperimentConfig['testcase_config']
  runner: {
    seed: number | null
    diff: DiffRunnerConfig
  }
  reporting: ExperimentConfig['reporting']
  cores: ExperimentConfig['cores']
}

interface DiffSpikeTargetsConfig {
  reference_core: string
  selected: string[]
  concurrency: number
  execution_timeout_seconds: number
}

interface DiffSpikeRunApiConfig {
  testcase_config: ExperimentConfig['testcase_config']
  runner: {
    seed: number | null
    diff_spike: DiffRunnerConfig
  }
  reporting: ExperimentConfig['reporting']
  targets: DiffSpikeTargetsConfig
}

interface ReplayRuntimeConfig {
  execution_timeout_seconds: number
}

interface ReplayRunConfig {
  replay: ReplayConfig
  reporting: ExperimentConfig['reporting']
  runtime: ReplayRuntimeConfig
}

type RunConfigDocument =
  | { kind: 'diff'; config: DiffRunApiConfig }
  | { kind: 'diff-spike'; config: DiffSpikeRunApiConfig }
  | { kind: 'replay'; config: ReplayRunConfig }

interface RunDraftCollection {
  diff: ExperimentConfig
  'diff-spike': ExperimentConfig
  replay: ReplayRunConfig
}

interface HealthResponse {
  status: string
  version: string
  queued_jobs: number
  running_jobs: number
  completed_jobs: number
}

interface ServiceBootstrapResponse {
  version: string
  bind_ip: string
  bind_port: number
  active_bind_ip: string
  active_bind_port: number
  password_required: boolean
  restart_required: boolean
}

interface ServiceSettingsResponse {
  bind_ip: string
  bind_port: number
  active_bind_ip: string
  active_bind_port: number
  password_enabled: boolean
  restart_required: boolean
}

interface ConfigRecord {
  id: string
  name: string
  description: string | null
  created_at_ms: number
  updated_at_ms: number
  config: RunConfigDocument
}

interface ConfigListResponse {
  draft_templates: {
    diff: DiffRunApiConfig
    diff_spike: DiffSpikeRunApiConfig
    replay: ReplayRunConfig
  }
  configs: ConfigRecord[]
}

interface PluginsResponse {
  load_error: string | null
  plugins: PluginSummary[]
}

interface PluginSummary {
  core_id: string
  capabilities: PluginCapabilitySummary[]
  doctor_counts: {
    pass: number
    disabled: number
    unsupported: number
    warn: number
    fail: number
  }
  metadata: {
    rv32: IsaProfileSummary
    rv64: IsaProfileSummary
    program_mem_range: [number, number]
  }
  doctor_report: {
    checks: Array<{
      label: string
      env_var: string | null
      status: 'Pass' | 'Disabled' | 'Unsupported' | 'Warn' | 'Fail'
      value: string
      note: string
    }>
  }
}

interface PluginCapabilitySummary {
  key: string
  label: string
  state: 'enabled' | 'disabled' | 'unsupported'
  supported: boolean
  enabled: boolean
  reason: string
}

interface IsaProfileSummary {
  supported: boolean
  supports_dual_hart: boolean
  max_hart_count: number
  coverage_modes: CoverageMode[]
  aligned_access: boolean
  unaligned_access: boolean
  max_float_extension: string
  extensions: string[]
}

interface JobEvent {
  timestamp_ms: number
  stream: 'system' | 'stdout' | 'stderr'
  line: string
}

interface JobRecord {
  id: string
  kind: string
  status: JobStatus
  created_at_ms: number
  updated_at_ms: number
  started_at_ms: number | null
  finished_at_ms: number | null
  message: string | null
  exit_code: number | null
  request: JsonValue
  events: JobEvent[]
}

interface JobListEntry {
  id: string
  kind: string
  status: JobStatus
  created_at_ms: number
  updated_at_ms: number
  started_at_ms: number | null
  finished_at_ms: number | null
  message: string | null
  exit_code: number | null
  event_count: number
}

interface JobResultResponse {
  job_id: string
  kind: string
  status: JobStatus
  available: boolean
  overview: JsonValue | null
  sections: ResultSection[]
  execution_reports: ExecutionReportSection[]
  replay_candidates: ReplayCandidate[]
  related_timelines?: JsonValue[]
  message: string | null
}

interface ReplayCandidate {
  id: string
  title: string
  group_id: string | null
}

interface ResultSection {
  id: string
  title: string
  report_type: string
  stage: string
  data: JsonValue
  detail_available?: boolean
  summary_only?: boolean
}

interface ExecutionReportSection {
  id: string
  title: string
  core_id: string
  isa_base: string
  data: JsonValue
  detail_available?: boolean
  summary_only?: boolean
}

const menuItems = [
  { key: 'plugins', icon: <ClusterOutlined />, label: 'Plugins' },
  { key: 'configs', icon: <SaveOutlined />, label: 'Configs' },
  { key: 'run', icon: <PlayCircleOutlined />, label: 'Run' },
  { key: 'jobs', icon: <DatabaseOutlined />, label: 'Jobs' },
  { key: 'results', icon: <FileSearchOutlined />, label: 'Results' },
]

function cloneExperiment<T>(value: T): T {
  return JSON.parse(JSON.stringify(value))
}

function storedServicePassword(): string {
  if (typeof window === 'undefined') return ''
  return window.localStorage.getItem(SERVICE_PASSWORD_STORAGE_KEY)?.trim() ?? ''
}

function persistServicePassword(value: string) {
  if (typeof window === 'undefined') return
  const normalized = value.trim()
  if (normalized) {
    window.localStorage.setItem(SERVICE_PASSWORD_STORAGE_KEY, normalized)
  } else {
    window.localStorage.removeItem(SERVICE_PASSWORD_STORAGE_KEY)
  }
}

function formatHex(value: number | null | undefined) {
  if (value === null || value === undefined) return '—'
  return `0x${value.toString(16)}`
}

function formatRegisterWrites(entries: JsonValue[] | null | undefined) {
  if (!entries?.length) return '—'
  return entries.map((entry) => `${entry.name}=0x${entry.value.toString(16)}`).join(', ')
}

function formatMemoryWrites(entries: JsonValue[] | null | undefined) {
  if (!entries?.length) return '—'
  return entries
    .map((entry) => `0x${(entry.address ?? entry.addr).toString(16)}=0x${entry.value.toString(16)}`)
    .join(', ')
}

function formatExceptions(entries: JsonValue[] | null | undefined) {
  if (!entries?.length) return '—'
  return entries
    .map((entry) => entry.raw ?? entry.name ?? entry.label ?? JSON.stringify(entry))
    .join(', ')
}

function formatTime(timestamp: number | null | undefined): string {
  if (!timestamp) return '—'
  return new Date(timestamp).toLocaleString()
}

function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  return value.toLocaleString()
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const password = storedServicePassword()
  const response = await fetch(path, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(password ? { [SERVICE_PASSWORD_HEADER]: password } : {}),
      ...(init?.headers ?? {}),
    },
  })
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`
    try {
      const payload = await response.json()
      message = payload.error ?? message
    } catch {
      message = await response.text()
    }
    throw new ApiRequestError(response.status, message)
  }
  return response.json() as Promise<T>
}

function statusColor(status: JobStatus) {
  switch (status) {
    case 'passed':
      return 'success'
    case 'failed':
      return 'error'
    case 'running':
      return 'processing'
    case 'cancelled':
      return 'default'
    default:
      return 'warning'
  }
}

function pluginCapabilityTone(state: PluginCapabilitySummary['state']) {
  if (state === 'enabled') return { color: 'green', label: '已启用' }
  if (state === 'disabled') return { color: 'gold', label: '未启用' }
  return { color: 'default', label: '不支持' }
}

function pluginOverallTone(plugin: PluginSummary) {
  const enabledCount = plugin.capabilities.filter((item) => item.state === 'enabled').length
  const disabledCount = plugin.capabilities.filter((item) => item.state === 'disabled').length
  if (enabledCount > 0 && disabledCount > 0) {
    return { color: 'gold', label: '部分启用' }
  }
  if (enabledCount > 0) {
    return { color: 'green', label: '已启用' }
  }
  if (plugin.capabilities.some((item) => item.state === 'disabled')) {
    return { color: 'default', label: '未启用' }
  }
  return { color: 'default', label: '无可用能力' }
}

const csrToggleFields: Array<{
  key: keyof CsrSelectionConfig
  label: string
}> = [
  { key: 'machine_csr_operands_enabled', label: 'Machine CSR' },
  { key: 'supervisor_csr_operands_enabled', label: 'Supervisor CSR' },
  { key: 'hypervisor_csr_operands_enabled', label: 'Hypervisor CSR' },
  { key: 'virtual_supervisor_csr_operands_enabled', label: 'Virtual Supervisor CSR' },
  { key: 'rnmi_csr_operands_enabled', label: 'RNMI CSR' },
  { key: 'floating_csr_operands_enabled', label: 'Floating CSR' },
  { key: 'vector_csr_operands_enabled', label: 'Vector CSR' },
  { key: 'debug_csr_operands_enabled', label: 'Debug CSR' },
]

const DEFAULT_DIFF_CASES = 5
const DEFAULT_DIFF_REDUCTION_ROUNDS = 5
const DEFAULT_DIFF_HISTORY_MIN_TEST_INSTRUCTIONS = 50
const DEFAULT_TARGET_CONCURRENCY = 30
const DEFAULT_EXTENSION_COUNT = 20
const DEFAULT_RV64_SPIKE_EXTENSIONS = [
  'B',
  'C',
  'D',
  'F',
  'H',
  'I',
  'M',
  'Q',
  'S',
  'Sdext',
  'Sm',
  'Smdbltrp',
  'Smrnmi',
  'Svinval',
  'Zaamo',
  'Zabha',
  'Zacas',
  'Zalasr',
  'Zalrsc',
  'Zawrs',
  'Zba',
  'Zbb',
  'Zbc',
  'Zbkb',
  'Zbkx',
  'Zbs',
  'Zca',
  'Zcb',
  'Zcd',
  'Zcmop',
  'Zcmp',
  'Zcmt',
  'Zfa',
  'Zfbfmin',
  'Zfh',
  'Zfhmin',
  'Zicbom',
  'Zicbop',
  'Zicboz',
  'Zicfilp',
  'Zicfiss',
  'Zicond',
  'Zicsr',
  'Zifencei',
  'Zihintntl',
  'Zihintpause',
  'Zimop',
  'Zkn',
  'Zknd',
  'Zkne',
  'Zknh',
  'Zksed',
  'Zksh',
  'Zvbb',
  'Zvbc',
  'Zvfbfmin',
  'Zvfbfwma',
  'Zvkg',
  'Zvkned',
  'Zvknha',
  'Zvks',
  'Zvksed',
  'Zvksh',
  'Zvl32b',
]

function defaultExtensionCounts() {
  return Object.fromEntries(
    DEFAULT_RV64_SPIKE_EXTENSIONS.map((extension) => [extension, DEFAULT_EXTENSION_COUNT]),
  )
}

function defaultDiffRunnerConfig(): DiffRunnerConfig {
  return {
    max_cases: DEFAULT_DIFF_CASES,
    max_reduction_rounds: DEFAULT_DIFF_REDUCTION_ROUNDS,
    history_dependent_diff_min_test_instructions: DEFAULT_DIFF_HISTORY_MIN_TEST_INSTRUCTIONS,
  }
}

function defaultReplayRuntimeConfig(): ReplayRuntimeConfig {
  return {
    execution_timeout_seconds: 30,
  }
}

function defaultDiffSpikeTargetsConfig(): DiffSpikeTargetsConfig {
  const fallback = createFallbackExperiment().cores
  return {
    reference_core: 'spike',
    selected: [],
    concurrency: fallback.concurrency,
    execution_timeout_seconds: fallback.execution_timeout_seconds,
  }
}

function runKindLabel(kind: RunKind) {
  switch (kind) {
    case 'diff':
      return 'Diff'
    case 'diff-spike':
      return 'Diff Spike'
    case 'replay':
      return 'Replay'
  }
}

function runKindApiPath(kind: RunKind) {
  switch (kind) {
    case 'diff':
      return '/api/jobs/diff'
    case 'diff-spike':
      return '/api/jobs/diff-spike'
    case 'replay':
      return '/api/jobs/replay'
  }
}

function jobKindLabel(kind: string) {
  if (kind === 'diff') return 'Diff'
  if (kind === 'diff-spike') return 'Diff Spike'
  if (kind === 'replay') return 'Replay'
  if (kind === 'render-timeline') return 'Timeline'
  return kind
}

function defaultMulticoreSyncConfig(): MulticoreSyncConfig {
  return {
    interaction_graphs: ['Ring', 'Star', 'AllPairs', 'RandomConnected'],
    interaction_slot_ratio: 0.35,
    shared_address_ratio: 0.7,
    independent_block_len_range: [4, 16],
    interaction_block_len_range: [2, 8],
    prefer_focused_sequences: true,
    address_topologies: ['SameAddress', 'SameCacheLine', 'DifferentCacheLine'],
    correlated_register_slot_ratio: 0.1,
    coupled_target_rendezvous_ratio: 0.5,
    cross_hart_lr_sc_scenarios: [],
    cross_hart_lr_sc_pair_count: 0,
    lr_sc_reservation_set_strategy: null,
    poll_budget_range: [256, 4096],
  }
}

function createFallbackExperiment(): ExperimentConfig {
  return {
    testcase_config: {
      isa_base: 'Rv64',
      seed: null,
      mem_size: 64,
      float_extension: 'fd',
      unaligned_access_required: false,
      extension_counts: defaultExtensionCounts(),
      random_config: {
        memory_access_config: {
          memory_base_address_range: [0, 0],
          memory_offset_immediate_range: [0, 16],
          memory_base_register_number_range: [5, 6],
        },
        register_operand_config: {
          integer_register_number_range: [8, 31],
          record_only_integer_register_number_range: [7, 7],
          floating_point_register_number_range: [13, 20],
          vector_register_number_range: [13, 20],
        },
        append_fflags_readback: true,
        csr_selection_config: {
          machine_csr_operands_enabled: true,
          supervisor_csr_operands_enabled: false,
          hypervisor_csr_operands_enabled: false,
          virtual_supervisor_csr_operands_enabled: false,
          rnmi_csr_operands_enabled: false,
          floating_csr_operands_enabled: true,
          vector_csr_operands_enabled: false,
          debug_csr_operands_enabled: false,
        },
        edge_case_probability: 0.2,
      },
      hart_config: { kind: 'single' },
    },
    runner: {
      seed: null,
      replay: { testcase_path: '' },
      diff: defaultDiffRunnerConfig(),
      diff_spike: defaultDiffRunnerConfig(),
    },
    reporting: {
      coverage_collection: 'off',
      emit_execution_json: true,
      emit_execution_markdown: true,
      delete_successful_pass_artifacts: true,
      delete_successful_run_artifacts: true,
      dedup: {
        enabled: true,
        database_path: null,
      },
    },
    cores: {
      selected: [],
      concurrency: DEFAULT_TARGET_CONCURRENCY,
      execution_timeout_seconds: 30,
    },
  }
}

function createFallbackReplayRunConfig(): ReplayRunConfig {
  return {
    replay: {
      testcase_path: '',
    },
    reporting: cloneExperiment(createFallbackExperiment().reporting),
    runtime: defaultReplayRuntimeConfig(),
  }
}

function normalizeExperiment(
  experiment: ExperimentConfig | null | undefined,
  template?: ExperimentConfig | null,
): ExperimentConfig {
  const next = cloneExperiment(experiment ?? template ?? createFallbackExperiment())
  delete next.runner.mode
  next.testcase_config.extension_counts ||= defaultExtensionCounts()
  next.testcase_config.random_config ||= createFallbackExperiment().testcase_config.random_config
  next.testcase_config.random_config.memory_access_config ||= {
    memory_base_address_range: [0, 0],
    memory_offset_immediate_range: [0, 16],
    memory_base_register_number_range: [5, 6],
  }
  next.testcase_config.random_config.register_operand_config ||= {
    integer_register_number_range: [8, 31],
    record_only_integer_register_number_range: [7, 7],
    floating_point_register_number_range: [13, 20],
    vector_register_number_range: [13, 20],
  }
  next.testcase_config.random_config.register_operand_config.record_only_integer_register_number_range ||=
    [7, 7]
  next.testcase_config.random_config.csr_selection_config ||= {
    machine_csr_operands_enabled: true,
    supervisor_csr_operands_enabled: false,
    hypervisor_csr_operands_enabled: false,
    virtual_supervisor_csr_operands_enabled: false,
    rnmi_csr_operands_enabled: false,
    floating_csr_operands_enabled: false,
    vector_csr_operands_enabled: false,
    debug_csr_operands_enabled: false,
  }
  next.runner.replay ||= { testcase_path: '' }
  next.runner.diff ||= defaultDiffRunnerConfig()
  next.runner.diff_spike ||= defaultDiffRunnerConfig()
  if (next.testcase_config.unaligned_access_required === null) {
    next.testcase_config.unaligned_access_required = false
  }
  if (next.testcase_config.hart_config.kind !== 'multi') {
    next.testcase_config.hart_config = { kind: 'single' }
  } else {
    next.testcase_config.hart_config.hart_count = Math.min(
      64,
      Math.max(2, Math.trunc(next.testcase_config.hart_config.hart_count || 2)),
    )
    next.testcase_config.hart_config.sync ||= defaultMulticoreSyncConfig()
    next.testcase_config.hart_config.sync.interaction_graphs ||= [
      'Ring',
      'Star',
      'AllPairs',
      'RandomConnected',
    ]
  }
  next.reporting.dedup ||= {
    enabled: true,
    database_path: null,
  }
  next.cores.selected ||= []
  return next
}

function normalizeReplayRunConfig(
  config: ReplayRunConfig | null | undefined,
  template?: ReplayRunConfig | null,
): ReplayRunConfig {
  const next = cloneExperiment(config ?? template ?? createFallbackReplayRunConfig())
  next.replay ||= { testcase_path: '' }
  next.reporting ||= cloneExperiment(createFallbackExperiment().reporting)
  next.reporting.dedup ||= {
    enabled: true,
    database_path: null,
  }
  next.runtime ||= defaultReplayRuntimeConfig()
  return next
}

function cleanOptionalText(value: string | null | undefined): string | null {
  const normalized = value?.trim() ?? ''
  return normalized ? normalized : null
}

function cleanStringList(values: string[]): string[] {
  return values.map((value) => value.trim()).filter(Boolean)
}

function preparedExperiment(experiment: ExperimentConfig): ExperimentConfig {
  const next = normalizeExperiment(experiment)
  delete next.runner.mode
  next.testcase_config.extension_counts = Object.fromEntries(
    Object.entries(next.testcase_config.extension_counts)
      .map(([key, value]) => [key.trim(), value] as const)
      .filter(([key]) => key.length > 0),
  )
  next.cores.selected = cleanStringList(next.cores.selected)
  next.reporting.dedup.database_path = cleanOptionalText(next.reporting.dedup.database_path)
  if (next.testcase_config.hart_config.kind !== 'multi') {
    next.testcase_config.hart_config = { kind: 'single' }
  }
  next.runner.replay = {
    testcase_path: next.runner.replay?.testcase_path.trim() ?? '',
  }
  next.runner.diff ||= defaultDiffRunnerConfig()
  next.runner.diff_spike ||= defaultDiffRunnerConfig()
  return next
}

function preparedReplayRunConfig(config: ReplayRunConfig): ReplayRunConfig {
  const next = normalizeReplayRunConfig(config)
  next.replay = {
    testcase_path: next.replay?.testcase_path.trim() ?? '',
  }
  next.reporting.dedup.database_path = cleanOptionalText(next.reporting.dedup.database_path)
  return next
}

function diffRunConfigFromExperiment(experiment: ExperimentConfig): DiffRunApiConfig {
  const next = preparedExperiment(experiment)
  return {
    testcase_config: cloneExperiment(next.testcase_config),
    runner: {
      seed: next.runner.seed ?? null,
      diff: cloneExperiment(next.runner.diff ?? defaultDiffRunnerConfig()),
    },
    reporting: cloneExperiment(next.reporting),
    cores: cloneExperiment(next.cores),
  }
}

function diffSpikeRunConfigFromExperiment(experiment: ExperimentConfig): DiffSpikeRunApiConfig {
  const next = preparedExperiment(experiment)
  return {
    testcase_config: cloneExperiment(next.testcase_config),
    runner: {
      seed: next.runner.seed ?? null,
      diff_spike: cloneExperiment(next.runner.diff_spike ?? defaultDiffRunnerConfig()),
    },
    reporting: cloneExperiment(next.reporting),
    targets: {
      ...defaultDiffSpikeTargetsConfig(),
      selected: cloneExperiment(next.cores.selected),
      concurrency: next.cores.concurrency,
      execution_timeout_seconds: next.cores.execution_timeout_seconds,
    },
  }
}

function experimentFromDiffRunConfig(config: DiffRunApiConfig): ExperimentConfig {
  return normalizeExperiment({
    testcase_config: cloneExperiment(config.testcase_config),
    runner: {
      seed: config.runner.seed ?? null,
      replay: { testcase_path: '' },
      diff: cloneExperiment(config.runner.diff),
      diff_spike: defaultDiffRunnerConfig(),
    },
    reporting: cloneExperiment(config.reporting),
    cores: cloneExperiment(config.cores),
  })
}

function experimentFromDiffSpikeRunConfig(config: DiffSpikeRunApiConfig): ExperimentConfig {
  return normalizeExperiment({
    testcase_config: cloneExperiment(config.testcase_config),
    runner: {
      seed: config.runner.seed ?? null,
      replay: { testcase_path: '' },
      diff: defaultDiffRunnerConfig(),
      diff_spike: cloneExperiment(config.runner.diff_spike),
    },
    reporting: cloneExperiment(config.reporting),
    cores: {
      selected: cloneExperiment(config.targets.selected),
      concurrency: config.targets.concurrency,
      execution_timeout_seconds: config.targets.execution_timeout_seconds,
    },
  })
}

function createRunDraftCollection(response: ConfigListResponse['draft_templates']): RunDraftCollection {
  return {
    diff: experimentFromDiffRunConfig(response.diff),
    'diff-spike': experimentFromDiffSpikeRunConfig(response.diff_spike),
    replay: normalizeReplayRunConfig(response.replay),
  }
}

function cloneRunDraftCollection(collection: RunDraftCollection): RunDraftCollection {
  return cloneExperiment(collection)
}

function setRunDraftByKind(
  collection: RunDraftCollection,
  kind: RunKind,
  draft: ExperimentConfig | ReplayRunConfig,
) {
  if (kind === 'replay') {
    collection.replay = draft as ReplayRunConfig
    return
  }
  if (kind === 'diff') {
    collection.diff = draft as ExperimentConfig
    return
  }
  collection['diff-spike'] = draft as ExperimentConfig
}

function configDocumentKind(document: RunConfigDocument): RunKind {
  return document.kind
}

function documentToDraft(document: RunConfigDocument): ExperimentConfig | ReplayRunConfig {
  switch (document.kind) {
    case 'diff':
      return experimentFromDiffRunConfig(document.config)
    case 'diff-spike':
      return experimentFromDiffSpikeRunConfig(document.config)
    case 'replay':
      return normalizeReplayRunConfig(document.config)
  }
}

function draftToDocument(kind: RunKind, draft: ExperimentConfig | ReplayRunConfig): RunConfigDocument {
  if (kind === 'diff') {
    return {
      kind,
      config: diffRunConfigFromExperiment(draft as ExperimentConfig),
    }
  }
  if (kind === 'diff-spike') {
    return {
      kind,
      config: diffSpikeRunConfigFromExperiment(draft as ExperimentConfig),
    }
  }
  return {
    kind,
    config: preparedReplayRunConfig(draft as ReplayRunConfig),
  }
}

function formatStructuredScalar(value: string | number | boolean | null) {
  if (value === null) return '—'
  if (typeof value === 'boolean') return value ? '是' : '否'
  return String(value)
}

function structuredArrayItemLabel(value: JsonValue, index: number) {
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const keys = ['title', 'label', 'name', 'core_id', 'core', 'id', 'implementation', 'kind']
    for (const key of keys) {
      const candidate = value[key]
      if (typeof candidate === 'string' && candidate.trim()) {
        return candidate
      }
    }
  }
  return `条目 ${index + 1}`
}

function StructuredValueRenderer(props: { value: JsonValue; depth?: number }) {
  const { value, depth = 0 } = props

  if (value === null || value === undefined) {
    return <Text type="secondary">—</Text>
  }

  if (typeof value === 'boolean') {
    return <Tag color={value ? 'green' : 'default'}>{value ? '是' : '否'}</Tag>
  }

  if (typeof value === 'string') {
    return value.trim() ? <Text>{value}</Text> : <Text type="secondary">—</Text>
  }

  if (typeof value === 'number') {
    return <Text>{String(value)}</Text>
  }

  if (Array.isArray(value)) {
    if (value.length === 0) {
      return <Text type="secondary">暂无条目</Text>
    }

    const scalarArray = value.every(
      (entry) =>
        entry === null ||
        typeof entry === 'string' ||
        typeof entry === 'number' ||
        typeof entry === 'boolean',
    )

    if (scalarArray) {
      return (
        <Flex wrap="wrap" gap={8}>
          {value.map((entry, index) => (
            <Tag key={`${depth}-scalar-${index}`}>{formatStructuredScalar(entry)}</Tag>
          ))}
        </Flex>
      )
    }

    return (
      <Collapse
        size="small"
        items={value.map((entry, index) => ({
          key: `${depth}-item-${index}`,
          label: structuredArrayItemLabel(entry, index),
          children: <StructuredValueRenderer value={entry} depth={depth + 1} />,
        }))}
      />
    )
  }

  const entries = Object.entries(value).filter(([, nestedValue]) => nestedValue !== undefined)
  if (entries.length === 0) {
    return <Text type="secondary">无字段</Text>
  }

  return (
    <div className="structured-block">
      {entries.map(([key, nestedValue]) => (
        <div key={`${depth}-${key}`} className="structured-row">
          <Text strong className="structured-key">
            {key}
          </Text>
          <div className="structured-value">
            <StructuredValueRenderer value={nestedValue} depth={depth + 1} />
          </div>
        </div>
      ))}
    </div>
  )
}

interface ResultHierarchyNode {
  id: string
  title: string
  kind: 'group' | 'section' | 'execution_report'
  children: ResultHierarchyNode[]
  section?: ResultSection
  executionReport?: ExecutionReportSection
  summarySection?: ResultSection
  inlineExecutionReports?: ExecutionReportSection[]
}

interface HeaderTagSpec {
  key: string
  label: string
  color?: string
}

function isTerminalStatus(status: JobStatus) {
  return status === 'passed' || status === 'failed' || status === 'cancelled'
}

function mergeJobResultDetails(
  next: JobResultResponse,
  previous: JobResultResponse | null,
): JobResultResponse {
  if (!previous || previous.job_id !== next.job_id) return next
  const fullSections = new Map(
    previous.sections
      .filter((section) => !section.summary_only)
      .map((section) => [section.id, section] as const),
  )
  const fullReports = new Map(
    previous.execution_reports
      .filter((report) => !report.summary_only)
      .map((report) => [report.id, report] as const),
  )
  return {
    ...next,
    sections: next.sections.map((section) =>
      section.summary_only ? fullSections.get(section.id) ?? section : section,
    ),
    execution_reports: next.execution_reports.map((report) =>
      report.summary_only ? fullReports.get(report.id) ?? report : report,
    ),
  }
}

function sectionBaseTitle(reportType: string) {
  switch (reportType) {
    case 'final_diff_summary':
      return 'Final Summary'
    case 'execution_state':
      return 'Execution Summary'
    case 'exception_removal':
      return 'Exception Trigger Filter'
    case 'exception_trigger':
      return 'Exception Trigger Diff'
    case 'exception_cause':
      return 'Exception Cause Diff'
    case 'write_removal':
      return 'Write Removal'
    case 'single_instruction_diff':
      return 'Single-Instruction Diff'
    case 'single_instruction_diff_failure':
      return 'Single-Instruction Diff Failure'
    case 'history_dependent_diff':
      return 'History-Dependent Diff'
    case 'history_dependent_diff_failure':
      return 'History-Dependent Diff Failure'
    case 'history_candidate':
      return 'History Candidate'
    case 'observation_probe':
      return 'Difference Classification'
    case 'testcase':
      return 'Testcase'
    case 'generation_summary':
      return 'Generation Summary'
    case 'multicore_sync_experiment_summary':
      return 'Multicore Sync Summary'
    case 'timeline_render_summary':
      return 'Timeline Summary'
    default:
      return humanizeConfigName(reportType)
  }
}

function humanizeConfigName(input: string) {
  return input
    .split(/[_-]+/)
    .filter(Boolean)
    .map((part) => {
      const upper = part.toUpperCase()
      if (upper === 'RV32' || upper === 'RV64' || upper === 'ISA') return upper
      return part.charAt(0).toUpperCase() + part.slice(1)
    })
    .join(' ')
}

function humanizePathSegment(segment: string) {
  if (segment.startsWith('pass_')) {
    const number = Number.parseInt(segment.slice(5), 10)
    return Number.isFinite(number) ? `Pass ${number}` : segment
  }

  if (segment === 'observation_probe') {
    return '差异性质判定'
  }

  return humanizeConfigName(segment)
}

function observationProbeOutcomeLabel(value: JsonValue | null | undefined) {
  const kind = value?.outcome?.kind
  switch (kind) {
    case 'confirmed':
      return '真实差异'
    case 'refuted':
      return '日志差异'
    case 'mismatch_disappeared':
      return '探针敏感差异'
    case 'inconclusive':
      return '待确认差异'
    default:
      return '差异性质判定'
  }
}

function readCoreId(value: JsonValue) {
  return value?.core_id ?? value?.core ?? value?.implementation ?? '—'
}

function readCoreList(value: JsonValue): string[] {
  if (Array.isArray(value?.core_ids)) return value.core_ids
  if (Array.isArray(value?.cores)) return value.cores
  if (Array.isArray(value?.implementations)) return value.implementations
  return []
}

function readCoreSummaryRows(value: JsonValue): JsonValue[] {
  if (Array.isArray(value?.core_summaries)) return value.core_summaries
  if (Array.isArray(value?.core_summary)) return value.core_summary
  if (Array.isArray(value?.implementations_summary)) return value.implementations_summary
  return []
}

function executionStateCoreCount(section: ResultSection) {
  const summaryRows = readCoreSummaryRows(section.data)
  return summaryRows.length || readCoreList(section.data).length
}

function executionStateExceptionCount(section: ResultSection) {
  return readCoreSummaryRows(section.data).reduce((total, row) => {
    const count = Number(row?.exception_count ?? 0)
    return Number.isFinite(count) ? total + count : total
  }, 0)
}

function differenceTypeSortRank(label: string) {
  switch (label) {
    case '初始化差异':
      return 0
    case '异常触发差异':
    case '异常触发筛选':
      return 1
    case '异常原因差异':
      return 2
    case '写入差异':
      return 3
    default:
      return 10
  }
}

function sortDifferenceTypeLabels(labels: Iterable<string>) {
  return [...labels].sort((left, right) => {
    const rankDiff = differenceTypeSortRank(left) - differenceTypeSortRank(right)
    if (rankDiff !== 0) return rankDiff
    return left.localeCompare(right, 'zh-CN')
  })
}

function localizationTypeSortRank(label: string) {
  switch (label) {
    case '单指令差异定位':
      return 0
    case '历史依赖差异定位':
      return 1
    case '单指令差异定位失败':
      return 2
    case '历史依赖差异定位失败':
      return 3
    case '真实差异':
      return 4
    case '日志差异':
      return 5
    case '探针敏感差异':
      return 6
    case '待确认差异':
      return 7
    default:
      return 10
  }
}

function sortLocalizationTypeLabels(labels: Iterable<string>) {
  return [...labels].sort((left, right) => {
    const rankDiff = localizationTypeSortRank(left) - localizationTypeSortRank(right)
    if (rankDiff !== 0) return rankDiff
    return left.localeCompare(right, 'zh-CN')
  })
}

function topLevelDifferenceTypeLabel(reportType: string) {
  switch (reportType) {
    case 'exception_removal':
      return '异常触发筛选'
    case 'exception_trigger':
      return '异常触发差异'
    case 'exception_cause':
      return '异常原因差异'
    case 'write_removal':
      return '写入差异'
    default:
      return null
  }
}

function localizationTypeLabel(section: ResultSection) {
  const reportType = section.report_type
  switch (reportType) {
    case 'single_instruction_diff':
      return '单指令差异定位'
    case 'history_dependent_diff':
      return '历史依赖差异定位'
    case 'single_instruction_diff_failure':
      return '单指令差异定位失败'
    case 'history_dependent_diff_failure':
      return '历史依赖差异定位失败'
    case 'observation_probe':
      return observationProbeOutcomeLabel(section.data)
    default:
      return null
  }
}

function sectionDisplayTitle(section: ResultSection) {
  if (section.report_type === 'observation_probe') {
    return observationProbeOutcomeLabel(section.data)
  }
  return sectionBaseTitle(section.report_type)
}

interface ExecutionStateInsights {
  topLevelDifferenceTypes: string[]
  localizationTypes: string[]
}

function executionStateInsights(
  section: ResultSection,
  node?: ResultHierarchyNode | null,
): ExecutionStateInsights {
  const differenceTypes = new Set<string>()
  const localizationTypes = new Set<string>()
  if (section.data.initialization_failure) {
    differenceTypes.add('初始化差异')
  }

  function visit(current: ResultHierarchyNode) {
    if (current.section) {
      const topLevel = topLevelDifferenceTypeLabel(current.section.report_type)
      if (topLevel) differenceTypes.add(topLevel)
      const localization = localizationTypeLabel(current.section)
      if (localization) localizationTypes.add(localization)
    }
    for (const child of current.children) {
      visit(child)
    }
  }

  if (node) {
    for (const child of node.children) {
      visit(child)
    }
  }

  return {
    topLevelDifferenceTypes: sortDifferenceTypeLabels(differenceTypes),
    localizationTypes: sortLocalizationTypeLabels(localizationTypes),
  }
}

function executionStateBatchRemovedCount(node?: ResultHierarchyNode | null) {
  if (!node) return 0
  let total = 0
  function visit(current: ResultHierarchyNode) {
    if (current.section?.report_type === 'exception_removal') {
      const removed = Number(
        current.section.data.removed_count ?? current.section.data.differences?.length ?? 0,
      )
      if (Number.isFinite(removed)) total += removed
    }
    for (const child of current.children) {
      visit(child)
    }
  }
  for (const child of node.children) {
    visit(child)
  }
  return total
}

function executionStateHeaderTags(
  section: ResultSection,
  node?: ResultHierarchyNode | null,
): HeaderTagSpec[] {
  const coreCount = executionStateCoreCount(section)
  const exceptionCount = executionStateExceptionCount(section)
  const insights = executionStateInsights(section, node)
  const batchRemovedCount = executionStateBatchRemovedCount(node)
  const tags: HeaderTagSpec[] = []
  if (section.data.test_instruction_count !== undefined) {
    tags.push({
      key: 'test-instruction-count',
      label: `${section.data.test_instruction_count} 指令`,
      color: 'blue',
    })
  }
  if (coreCount > 0) {
    tags.push({
      key: 'core-count',
      label: `${coreCount} 核心`,
      color: 'default',
    })
  }
  tags.push({
    key: 'exception-count',
    label: `${exceptionCount} 异常`,
    color: exceptionCount > 0 ? 'orange' : 'default',
  })
  for (const differenceType of insights.topLevelDifferenceTypes) {
    tags.push({
      key: `difference-type-${differenceType}`,
      label: differenceType,
      color: 'magenta',
    })
  }
  if (batchRemovedCount > 0) {
    tags.push({
      key: 'exception-batch-removed-count',
      label: `批量移除 ${batchRemovedCount}`,
      color: 'orange',
    })
  }
  for (const localizationType of insights.localizationTypes) {
    tags.push({
      key: `localization-type-${localizationType}`,
      label: localizationType,
      color: 'purple',
    })
  }
  return tags
}

interface ExecutionReportStats {
  totalRows: number
  traceableRows: number
  frameworkRows: number
  traceableWriteRows: number
  frameworkWriteRows: number
  traceableExceptionRows: number
  frameworkExceptionRows: number
}

function isTraceableExecutionRow(row: JsonValue) {
  if (row?.kind === 'traceable') return true
  return row?.trace_slot !== null && row?.trace_slot !== undefined
}

function rowHasWrites(row: JsonValue) {
  return (row?.register_writes?.length ?? 0) > 0 || (row?.memory_writes?.length ?? 0) > 0
}

function rowHasExceptions(row: JsonValue) {
  return (row?.exceptions?.length ?? 0) > 0
}

function executionReportStats(report: ExecutionReportSection): ExecutionReportStats {
  const rows = Array.isArray(report.data.rows) ? report.data.rows : []
  if (rows.length === 0 && report.data.summary) {
    const totalRows = Number(report.data.summary.total_rows ?? 0)
    const traceableRows = Number(report.data.summary.traceable_rows ?? 0)
    const writeRows = Number(report.data.summary.write_rows ?? 0)
    const exceptionRows = Number(report.data.summary.exception_rows ?? 0)
    return {
      totalRows: Number.isFinite(totalRows) ? totalRows : 0,
      traceableRows: Number.isFinite(traceableRows) ? traceableRows : 0,
      frameworkRows:
        Number.isFinite(totalRows) && Number.isFinite(traceableRows)
          ? Math.max(0, totalRows - traceableRows)
          : 0,
      traceableWriteRows: Number.isFinite(writeRows) ? writeRows : 0,
      frameworkWriteRows: 0,
      traceableExceptionRows: Number.isFinite(exceptionRows) ? exceptionRows : 0,
      frameworkExceptionRows: 0,
    }
  }
  let traceableRows = 0
  let frameworkRows = 0
  let traceableWriteRows = 0
  let frameworkWriteRows = 0
  let traceableExceptionRows = 0
  let frameworkExceptionRows = 0

  for (const row of rows) {
    const traceable = isTraceableExecutionRow(row)
    if (traceable) {
      traceableRows += 1
      if (rowHasWrites(row)) traceableWriteRows += 1
      if (rowHasExceptions(row)) traceableExceptionRows += 1
    } else {
      frameworkRows += 1
      if (rowHasWrites(row)) frameworkWriteRows += 1
      if (rowHasExceptions(row)) frameworkExceptionRows += 1
    }
  }

  return {
    totalRows: rows.length,
    traceableRows,
    frameworkRows,
    traceableWriteRows,
    frameworkWriteRows,
    traceableExceptionRows,
    frameworkExceptionRows,
  }
}

function executionReportHeaderTags(report: ExecutionReportSection): HeaderTagSpec[] {
  const stats = executionReportStats(report)
  const tags: HeaderTagSpec[] = [{ key: 'isa-base', label: report.isa_base }]
  tags.push({ key: 'traceable-rows', label: `${stats.traceableRows} Traceable`, color: 'blue' })
  tags.push({ key: 'traceable-write-rows', label: `${stats.traceableWriteRows} 写`, color: 'cyan' })
  tags.push({
    key: 'traceable-exception-rows',
    label: `${stats.traceableExceptionRows} 异常`,
    color: stats.traceableExceptionRows > 0 ? 'orange' : 'default',
  })
  return tags
}

function numericCount(value: unknown): number | null {
  const count = Number(value)
  return Number.isFinite(count) ? count : null
}

function hasValue(value: unknown) {
  return value !== null && value !== undefined
}

function sectionDifferenceCount(section: ResultSection): number {
  if (Array.isArray(section.data.differences)) {
    return section.data.differences.length
  }
  return numericCount(section.data.difference_count) ?? 0
}

function sectionObservationCount(section: ResultSection): number {
  if (Array.isArray(section.data.observations)) {
    return section.data.observations.length
  }
  return numericCount(section.data.observation_count) ?? 0
}

function sectionRegisterProbeCount(section: ResultSection): number {
  if (Array.isArray(section.data.register_probes)) {
    return section.data.register_probes.length
  }
  return numericCount(section.data.register_probe_count) ?? 0
}

function sectionMemoryProbeCount(section: ResultSection): number {
  if (Array.isArray(section.data.memory_probes)) {
    return section.data.memory_probes.length
  }
  return numericCount(section.data.memory_probe_count) ?? 0
}

function shouldAutoLoadSectionDetail(section: ResultSection) {
  if (!section.summary_only || !section.detail_available) return false
  switch (section.report_type) {
    case 'exception_removal':
    case 'exception_trigger':
    case 'exception_cause':
    case 'write_removal':
    case 'single_instruction_diff': {
      const differenceCount = sectionDifferenceCount(section)
      return differenceCount > 0 && differenceCount <= AUTO_LOAD_SECTION_DIFFERENCE_LIMIT
    }
    case 'observation_probe':
      return (
        sectionObservationCount(section) <= AUTO_LOAD_SECTION_OBSERVATION_LIMIT &&
        sectionRegisterProbeCount(section) <= AUTO_LOAD_SECTION_PROBE_LIST_LIMIT &&
        sectionMemoryProbeCount(section) <= AUTO_LOAD_SECTION_PROBE_LIST_LIMIT
      )
    default:
      return false
  }
}

function sectionHeaderTags(section: ResultSection): HeaderTagSpec[] {
  if (section.report_type === 'execution_state') {
    return executionStateHeaderTags(section)
  }
  const fields = section.data?.fields
  const tags: HeaderTagSpec[] = []
  const differenceCount = sectionDifferenceCount(section)
  const observationCount = sectionObservationCount(section)
  if (section.stage) {
    tags.push({ key: 'stage', label: section.stage })
  }
  if (hasValue(section.data.final_test_instruction_count)) {
    tags.push({
      key: 'final-test-instruction-count',
      label: `${section.data.final_test_instruction_count} 指令`,
      color: 'blue',
    })
  }
  if (hasValue(section.data.removed_count)) {
    tags.push({
      key: 'removed-count',
      label: `移除 ${section.data.removed_count}`,
      color: 'orange',
    })
  }
  if (differenceCount > 0) {
    tags.push({
      key: 'difference-count',
      label: `${differenceCount} 差异`,
      color: 'volcano',
    })
  }
  if (section.report_type === 'history_dependent_diff' && fields?.history_instruction_count !== undefined) {
    tags.push({
      key: 'history-instruction-count',
      label: `${fields.history_instruction_count} 历史指令`,
      color: 'purple',
    })
  }
  if (section.report_type === 'observation_probe' && observationCount > 0) {
    tags.push({
      key: 'observation-count',
      label: `${observationCount} 观测`,
      color: 'cyan',
    })
  }
  return tags
}

function isPassGroupNode(node: ResultHierarchyNode) {
  return node.kind === 'group' && (lastGroupSegment(node)?.startsWith('pass_') ?? false)
}

function descendantSections(node: ResultHierarchyNode): ResultSection[] {
  const sections: ResultSection[] = []
  function visit(current: ResultHierarchyNode) {
    if (current.section) {
      sections.push(current.section)
    }
    for (const child of current.children) {
      visit(child)
    }
  }
  for (const child of node.children) {
    visit(child)
  }
  return sections
}

function descendantExecutionReports(node: ResultHierarchyNode): ExecutionReportSection[] {
  const reports: ExecutionReportSection[] = []
  function visit(current: ResultHierarchyNode) {
    if (current.executionReport) {
      reports.push(current.executionReport)
    }
    reports.push(...(current.inlineExecutionReports ?? []))
    for (const child of current.children) {
      visit(child)
    }
  }
  visit(node)
  return reports
}

function isLocalizationGroupSegment(segment: string | null) {
  return (
    !!segment &&
    (segment.startsWith('single_instruction_diff_') ||
      segment.startsWith('single_step_') ||
      segment.startsWith('history_dependent_diff_') ||
      segment.startsWith('write_history_') ||
      segment === 'observation_probe' ||
      segment.startsWith('observation_probe_'))
  )
}

function directPassExecutionReports(node: ResultHierarchyNode): ExecutionReportSection[] {
  if (!isPassGroupNode(node)) return []
  return node.children.flatMap((child) => {
    if (child.kind !== 'group' || isLocalizationGroupSegment(lastGroupSegment(child))) return []
    return child.inlineExecutionReports ?? []
  })
}

function sectionIsMeaningfulDifference(section: ResultSection) {
  return section.report_type !== 'execution_state' && section.report_type !== 'testcase'
}

function passGroupDifferenceSections(node: ResultHierarchyNode) {
  return descendantSections(node).filter(sectionIsMeaningfulDifference)
}

function passGroupHasVisibleDifference(node: ResultHierarchyNode) {
  return passGroupDifferenceSections(node).length > 0
}

function passGroupExecutedInstructionCount(node: ResultHierarchyNode) {
  const reports = directPassExecutionReports(node)
  if (!reports.length) return null
  const counts = reports
    .map((report) => executionReportStats(report).traceableRows)
    .filter((count) => Number.isFinite(count))
  if (!counts.length) return null
  return Math.min(...counts)
}

function passGroupProbeOutcomeLabels(node: ResultHierarchyNode) {
  return passGroupDifferenceSections(node)
    .filter((section) => section.report_type === 'observation_probe')
    .map((section) => observationProbeOutcomeLabel(section.data))
}

function passGroupSummary(node: ResultHierarchyNode) {
  const sections = passGroupDifferenceSections(node)
  const exceptionCount = node.summarySection ? executionStateExceptionCount(node.summarySection) : 0
  const executedInstructionCount = passGroupExecutedInstructionCount(node)
  const hasExceptionDifference = sections.some((section) =>
    ['exception_removal', 'exception_trigger', 'exception_cause'].includes(section.report_type),
  )
  const hasWriteDifference = sections.some((section) => section.report_type === 'write_removal')
  const batchRemovedCount = sections
    .filter((section) => section.report_type === 'exception_removal')
    .reduce((total, section) => total + (numericCount(section.data.removed_count) ?? 0), 0)
  return {
    coreCount: node.summarySection ? executionStateCoreCount(node.summarySection) : 0,
    exceptionCount,
    executedInstructionCount,
    hasExceptionDifference,
    hasWriteDifference,
    batchRemovedCount,
    probeOutcomeLabels: [...new Set(passGroupProbeOutcomeLabels(node))],
  }
}

function collectNodeSummary(node: ResultHierarchyNode): {
  passCount: number
  coreCount: number
  exceptionPassCount: number
  writePassCount: number
  logDifferencePassCount: number
  realDifferencePassCount: number
  probeSensitivePassCount: number
  pendingDifferencePassCount: number
} {
  const coreIds = new Set<string>()
  let passCount = 0
  let exceptionPassCount = 0
  let writePassCount = 0
  let logDifferencePassCount = 0
  let realDifferencePassCount = 0
  let probeSensitivePassCount = 0
  let pendingDifferencePassCount = 0

  function visit(current: ResultHierarchyNode) {
    if (isPassGroupNode(current) && current.summarySection && passGroupHasVisibleDifference(current)) {
      passCount += 1
      for (const coreId of readCoreList(current.summarySection.data)) {
        if (typeof coreId === 'string' && coreId.trim()) {
          coreIds.add(coreId)
        }
      }
      const summary = passGroupSummary(current)
      if (summary.hasExceptionDifference) {
        exceptionPassCount += 1
      }
      if (summary.hasWriteDifference) {
        writePassCount += 1
      }
      for (const label of summary.probeOutcomeLabels) {
        if (label === '日志差异') logDifferencePassCount += 1
        if (label === '真实差异') realDifferencePassCount += 1
        if (label === '探针敏感差异') probeSensitivePassCount += 1
        if (label === '待确认差异') pendingDifferencePassCount += 1
      }
    }

    if (current.executionReport?.core_id?.trim()) {
      coreIds.add(current.executionReport.core_id)
    }

    for (const report of current.inlineExecutionReports ?? []) {
      if (report.core_id.trim()) {
        coreIds.add(report.core_id)
      }
    }

    for (const child of current.children) {
      visit(child)
    }
  }

  visit(node)

  return {
    passCount,
    coreCount: coreIds.size,
    exceptionPassCount,
    writePassCount,
    logDifferencePassCount,
    realDifferencePassCount,
    probeSensitivePassCount,
    pendingDifferencePassCount,
  }
}

function groupHeaderTags(node: ResultHierarchyNode): HeaderTagSpec[] {
  if (isPassGroupNode(node) && node.summarySection) {
    const summary = passGroupSummary(node)
    const tags: HeaderTagSpec[] = []
    if (summary.executedInstructionCount !== null) {
      tags.push({
        key: 'executed-instruction-count',
        label: `${summary.executedInstructionCount} 指令`,
        color: 'blue',
      })
    }
    if (summary.hasExceptionDifference) {
      tags.push({ key: 'exception-difference', label: '异常差异', color: 'orange' })
    }
    if (summary.batchRemovedCount > 0) {
      tags.push({
        key: 'exception-batch-removed-count',
        label: `批量移除 ${summary.batchRemovedCount}`,
        color: 'orange',
      })
    }
    if (summary.hasWriteDifference) {
      tags.push({ key: 'write-difference', label: '写入差异', color: 'magenta' })
    }
    for (const label of summary.probeOutcomeLabels) {
      tags.push({
        key: `probe-outcome-${label}`,
        label,
        color: label === '真实差异' ? 'red' : label === '日志差异' ? 'cyan' : 'purple',
      })
    }
    return tags
  }
  if (node.summarySection) {
    return executionStateHeaderTags(node.summarySection, node)
  }
  const summary = collectNodeSummary(node)
  const tags: HeaderTagSpec[] = []
  if (summary.passCount > 0) {
    tags.push({ key: 'pass-count', label: `${summary.passCount} Pass`, color: 'blue' })
  }
  if (summary.exceptionPassCount > 0) {
    tags.push({
      key: 'exception-pass-count',
      label: `${summary.exceptionPassCount} 异常差异`,
      color: 'orange',
    })
  }
  if (summary.writePassCount > 0) {
    tags.push({
      key: 'write-pass-count',
      label: `${summary.writePassCount} 写入差异`,
      color: 'magenta',
    })
  }
  if (summary.logDifferencePassCount > 0) {
    tags.push({
      key: 'log-difference-pass-count',
      label: `${summary.logDifferencePassCount} 日志差异`,
      color: 'cyan',
    })
  }
  if (summary.realDifferencePassCount > 0) {
    tags.push({
      key: 'real-difference-pass-count',
      label: `${summary.realDifferencePassCount} 真实差异`,
      color: 'red',
    })
  }
  if (summary.probeSensitivePassCount > 0) {
    tags.push({
      key: 'probe-sensitive-pass-count',
      label: `${summary.probeSensitivePassCount} 探针敏感差异`,
      color: 'purple',
    })
  }
  if (summary.pendingDifferencePassCount > 0) {
    tags.push({
      key: 'pending-difference-pass-count',
      label: `${summary.pendingDifferencePassCount} 待确认差异`,
      color: 'gold',
    })
  }
  return tags
}

function nodeHeaderTags(node: ResultHierarchyNode): HeaderTagSpec[] {
  if (node.kind === 'group') {
    return groupHeaderTags(node)
  }
  if (node.kind === 'section' && node.section) {
    return sectionHeaderTags(node.section)
  }
  if (node.kind === 'execution_report' && node.executionReport) {
    return executionReportHeaderTags(node.executionReport)
  }
  return []
}

function renderHierarchyHeader(title: string, tags: HeaderTagSpec[], action?: ReactNode) {
  return (
    <Flex justify="space-between" align="center" wrap="wrap" gap={12}>
      <Space wrap size={[8, 8]}>
        <Text strong>{title}</Text>
        {tags.map((tag) => (
          <Tag key={`${title}-${tag.key}`} color={tag.color}>
            {tag.label}
          </Tag>
        ))}
      </Space>
      {action}
    </Flex>
  )
}

function renderReplayAction(
  candidate: ReplayCandidate | undefined,
  quickReplayCandidateId: string | null,
  onReplay: (candidate: ReplayCandidate) => void,
) {
  if (!candidate) return null
  return (
    <Button
      size="small"
      type="link"
      icon={<PlayCircleOutlined />}
      loading={quickReplayCandidateId === candidate.id}
      onMouseDown={(event) => event.stopPropagation()}
      onClick={(event) => {
        event.stopPropagation()
        onReplay(candidate)
      }}
    >
      Replay
    </Button>
  )
}

function renderLazyDetailAlert(options: {
  visible: boolean | undefined
  loading?: boolean
  message: string
  description: string
  buttonLabel: string
  onLoad?: () => void
}) {
  if (!options.visible) return null
  return (
    <Alert
      type="info"
      showIcon
      message={options.message}
      description={
        <Space wrap>
          <Text type="secondary">{options.description}</Text>
          <Button size="small" loading={options.loading} onClick={options.onLoad}>
            {options.buttonLabel}
          </Button>
        </Space>
      }
    />
  )
}

function formatPercent(value: number | null | undefined, digits = 2) {
  if (value === null || value === undefined) return '—'
  return `${(value * 100).toFixed(digits)}%`
}

function formatBooleanText(
  value: boolean | null | undefined,
  truthy = '是',
  falsy = '否',
) {
  if (value === null || value === undefined) return '—'
  return value ? truthy : falsy
}

function reportFields(section: ResultSection) {
  if (section.data?.fields && typeof section.data.fields === 'object') {
    return section.data.fields
  }
  return {}
}

function dedupStatusText(dedup: JsonValue | null | undefined) {
  if (!dedup) return '—'
  if (dedup.status === 'first_seen') return '首次出现'
  if (dedup.status === 'duplicate') {
    const previousCount = dedup.previous_count ?? 0
    return `重复，历史 ${previousCount} 次`
  }
  return dedup.status ?? '—'
}

function renderDedupBlock(dedup: JsonValue | null | undefined) {
  if (!dedup) return null
  return (
    <Card size="small" title="自动去重">
      <Descriptions size="small" column={2}>
        <Descriptions.Item label="状态">{dedupStatusText(dedup)}</Descriptions.Item>
        <Descriptions.Item label="自动标签">{dedup.auto_tag ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="作用域">{dedup.scope ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="碰撞保护">{dedup.collision_guard ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="Family 指纹" span={2}>
          {dedup.family_fingerprint ?? '—'}
        </Descriptions.Item>
        <Descriptions.Item label="Strict 指纹" span={2}>
          {dedup.strict_fingerprint ?? '—'}
        </Descriptions.Item>
        {dedup.first_seen_run_root ? (
          <Descriptions.Item label="首次 Run" span={2}>
            {dedup.first_seen_run_root}
          </Descriptions.Item>
        ) : null}
        {dedup.first_seen_report_path ? (
          <Descriptions.Item label="首次报告" span={2}>
            {dedup.first_seen_report_path}
          </Descriptions.Item>
        ) : null}
        <Descriptions.Item label="数据库" span={2}>
          {dedup.database_path ?? '—'}
        </Descriptions.Item>
        {dedup.malformed_records_ignored ? (
          <Descriptions.Item label="忽略坏记录" span={2}>
            {dedup.malformed_records_ignored}
          </Descriptions.Item>
        ) : null}
      </Descriptions>
    </Card>
  )
}

function renderWriteDifferenceDetails(diff: JsonValue, rowKeyPrefix: string) {
  return (
    <Flex vertical gap={16}>
      <Descriptions size="small" column={2}>
        <Descriptions.Item label="测试索引">{diff.test_index ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="全局索引">{diff.global_index ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="分类">{diff.classification ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="指令">{diff.instruction ?? '—'}</Descriptions.Item>
        {diff.cause_detail ? (
          <Descriptions.Item label="原因" span={2}>
            {diff.cause_detail}
          </Descriptions.Item>
        ) : null}
      </Descriptions>
      {renderDedupBlock(diff.dedup)}
      <Table
        size="small"
        pagination={false}
        rowKey={(row: any) => `${rowKeyPrefix}-${readCoreId(row)}`}
        columns={[
          { title: '核心', render: (_, row: JsonValue) => readCoreId(row) },
          { title: '指令', dataIndex: 'instruction' },
          { title: '寄存器上下文', dataIndex: 'register_context' },
          { title: '内存上下文', dataIndex: 'memory_context' },
          {
            title: '寄存器写',
            render: (_, row: JsonValue) => formatRegisterWrites(row.register_writes),
          },
          {
            title: '内存写',
            render: (_, row: JsonValue) => formatMemoryWrites(row.memory_writes),
          },
        ]}
        dataSource={diff.rows ?? []}
      />
    </Flex>
  )
}

function renderWriteDifferenceBrief(diff: JsonValue | null | undefined) {
  if (!diff) return <Text type="secondary">—</Text>
  return (
    <Descriptions size="small" column={2}>
      <Descriptions.Item label="测试索引">{diff.test_index ?? '—'}</Descriptions.Item>
      <Descriptions.Item label="全局索引">{diff.global_index ?? '—'}</Descriptions.Item>
      <Descriptions.Item label="分类">{diff.classification ?? '—'}</Descriptions.Item>
      <Descriptions.Item label="指令">{diff.instruction ?? '—'}</Descriptions.Item>
      {diff.cause_detail ? (
        <Descriptions.Item label="原因" span={2}>
          {diff.cause_detail}
        </Descriptions.Item>
      ) : null}
    </Descriptions>
  )
}

function renderExceptionDifferenceDetails(diff: JsonValue, rowKeyPrefix: string) {
  return (
    <Flex vertical gap={16}>
      <Descriptions size="small" column={2}>
        <Descriptions.Item label="测试索引">{diff.test_index ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="全局索引">{diff.global_index ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="指令" span={2}>
          {diff.instruction ?? '—'}
        </Descriptions.Item>
      </Descriptions>
      {renderDedupBlock(diff.dedup)}
      <Table
        size="small"
        pagination={false}
        rowKey={(row: any) => `${rowKeyPrefix}-${readCoreId(row)}`}
        columns={[
          { title: '核心', render: (_, row: JsonValue) => readCoreId(row) },
          { title: '指令', dataIndex: 'instruction' },
          { title: '寄存器上下文', dataIndex: 'register_context' },
          { title: '内存上下文', dataIndex: 'memory_context' },
          {
            title: '异常',
            render: (_, row: JsonValue) => formatExceptions(row.exceptions),
          },
        ]}
        dataSource={diff.rows ?? []}
      />
    </Flex>
  )
}

function configuredCoreIdsFromJob(job: JobRecord | null | undefined): string[] {
  const config = job?.request?.config
  if (!config) return []
  if (job?.kind === 'diff-spike') return config.targets?.selected ?? []
  if (job?.kind === 'diff') return config.cores?.selected ?? []
  return []
}

function JobConfigSummary({ job }: { job: JobRecord }) {
  const config = job.request?.config ?? {}
  const testcaseConfig = config.testcase_config ?? {}
  const runnerConfig =
    job.kind === 'diff-spike'
      ? config.runner?.diff_spike
      : job.kind === 'diff'
        ? config.runner?.diff
        : null
  const runtimeConfig = job.kind === 'diff-spike' ? config.targets : config.cores ?? config.runtime
  const configuredCores = configuredCoreIdsFromJob(job)
  const extensionEntries = Object.entries(testcaseConfig.extension_counts ?? {})

  return (
    <Flex vertical gap={14}>
      <Descriptions size="small" column={3}>
        <Descriptions.Item label="任务">{job.id}</Descriptions.Item>
        <Descriptions.Item label="类型">{jobKindLabel(job.kind)}</Descriptions.Item>
        <Descriptions.Item label="状态">
          <Badge status={statusColor(job.status)} text={job.status} />
        </Descriptions.Item>
        <Descriptions.Item label="ISA">{testcaseConfig.isa_base ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="浮点">{testcaseConfig.float_extension ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="Seed">{testcaseConfig.seed ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="Hart">
          {testcaseConfig.hart_config?.kind ?? '—'}
        </Descriptions.Item>
        <Descriptions.Item label="内存大小">{testcaseConfig.mem_size ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="非对齐">
          {formatBooleanText(testcaseConfig.unaligned_access_required)}
        </Descriptions.Item>
        <Descriptions.Item label="Max Cases">{runnerConfig?.max_cases ?? '—'}</Descriptions.Item>
        <Descriptions.Item label="归约轮数">
          {runnerConfig?.max_reduction_rounds ?? '—'}
        </Descriptions.Item>
        <Descriptions.Item label="超时(s)">
          {runtimeConfig?.execution_timeout_seconds ?? '—'}
        </Descriptions.Item>
        <Descriptions.Item label={job.kind === 'diff-spike' ? 'Spike 对比目标' : '核心'} span={3}>
          {configuredCores.length ? (
            <Space wrap>
              {configuredCores.map((coreId) => (
                <Tag key={`${job.id}-${coreId}`}>{coreId}</Tag>
              ))}
            </Space>
          ) : (
            <Text type="secondary">未显式选择</Text>
          )}
        </Descriptions.Item>
        <Descriptions.Item label="扩展计数" span={3}>
          {extensionEntries.length ? (
            <Space wrap>
              {extensionEntries.map(([extension, count]) => (
                <Tag key={`${job.id}-${extension}`}>
                  {extension}: {String(count)}
                </Tag>
              ))}
            </Space>
          ) : (
            <Text type="secondary">—</Text>
          )}
        </Descriptions.Item>
      </Descriptions>
      <Collapse
        size="small"
        items={[
          {
            key: `${job.id}-request-json`,
            label: '完整请求配置',
            children: <StructuredValueRenderer value={job.request} />,
          },
        ]}
      />
    </Flex>
  )
}

function formatProbeValues(perImplementation: Record<string, number | null | undefined>) {
  const entries = Object.entries(perImplementation ?? {})
  if (entries.length === 0) return '—'
  return entries
    .map(([coreId, value]) => `${coreId}: ${value === null || value === undefined ? '—' : formatHex(value)}`)
    .join(' | ')
}

function buildResultHierarchy(result: JobResultResponse | null): ResultHierarchyNode[] {
  if (!result) return []
  const root: ResultHierarchyNode[] = []

  function ensureGroup(
    children: ResultHierarchyNode[],
    part: string,
    prefix: string[],
  ): ResultHierarchyNode {
    const id = `group:${prefix.join('/')}`
    let node = children.find((child) => child.kind === 'group' && child.id === id)
    if (!node) {
      node = {
        id,
        title: humanizePathSegment(part),
        kind: 'group',
        children: [],
        inlineExecutionReports: [],
      }
      children.push(node)
    }
    return node
  }

  function ensureParent(path: string) {
    const parts = path.split('/').filter(Boolean)
    let children = root
    const prefix: string[] = []
    let parentGroup: ResultHierarchyNode | null = null
    for (const part of parts.slice(0, -1)) {
      prefix.push(part)
      const group = ensureGroup(children, part, prefix)
      parentGroup = group
      children = group.children
    }
    return { children, parentGroup }
  }

  for (const section of result.sections) {
    const { children, parentGroup } = ensureParent(section.id)
    if (section.report_type === 'execution_state' && parentGroup) {
      parentGroup.summarySection = section
      continue
    }
    children.push({
      id: `section:${section.id}`,
      title: sectionDisplayTitle(section),
      kind: 'section',
      children: [],
      section,
    })
  }

  for (const report of result.execution_reports) {
    const { children, parentGroup } = ensureParent(report.id)
    if (parentGroup) {
      parentGroup.inlineExecutionReports = [...(parentGroup.inlineExecutionReports ?? []), report]
      continue
    }
    children.push({
      id: `execution:${report.id}`,
      title: report.core_id,
      kind: 'execution_report',
      children: [],
      executionReport: report,
    })
  }

  return sortHierarchyNodes(root)
}

function resultSectionSortRank(reportType: string) {
  switch (reportType) {
    case 'testcase':
      return 0
    case 'exception_removal':
      return 10
    case 'exception_trigger':
      return 11
    case 'exception_cause':
      return 12
    case 'write_removal':
      return 20
    case 'single_instruction_diff':
      return 30
    case 'single_instruction_diff_failure':
      return 31
    case 'history_dependent_diff':
      return 40
    case 'history_dependent_diff_failure':
      return 41
    case 'observation_probe':
      return 50
    default:
      return 100
  }
}

function lastGroupSegment(node: ResultHierarchyNode) {
  if (node.kind !== 'group') return null
  const groupPath = node.id.startsWith('group:') ? node.id.slice('group:'.length) : node.id
  const parts = groupPath.split('/').filter(Boolean)
  return parts.at(-1) ?? null
}

function resultGroupSortRank(node: ResultHierarchyNode) {
  const segment = lastGroupSegment(node)
  if (!segment) return 100
  if (segment.startsWith('pass_')) return -10
  if (segment.startsWith('single_instruction_diff_') || segment.startsWith('single_step_')) {
    return 30
  }
  if (segment.startsWith('history_dependent_diff_') || segment.startsWith('write_history_')) {
    return 40
  }
  if (segment === 'observation_probe' || segment.startsWith('observation_probe_')) {
    return 50
  }
  return 100
}

function hierarchyNodeSortRank(node: ResultHierarchyNode) {
  if (node.kind === 'section' && node.section) {
    return resultSectionSortRank(node.section.report_type)
  }
  if (node.kind === 'group') {
    return resultGroupSortRank(node)
  }
  return 1000
}

function compareExecutionReports(
  left: ExecutionReportSection,
  right: ExecutionReportSection,
  node?: ResultHierarchyNode,
) {
  const coreOrder = new Map(
    readCoreList(node?.summarySection?.data ?? {}).map((coreId, index) => [coreId, index]),
  )
  const leftRank = coreOrder.get(left.core_id) ?? Number.MAX_SAFE_INTEGER
  const rightRank = coreOrder.get(right.core_id) ?? Number.MAX_SAFE_INTEGER
  if (leftRank !== rightRank) return leftRank - rightRank
  return left.core_id.localeCompare(right.core_id, 'zh-CN', { numeric: true })
}

function sortHierarchyNodes(nodes: ResultHierarchyNode[]): ResultHierarchyNode[] {
  return [...nodes]
    .map((node) => {
      const nextNode = {
        ...node,
        children: sortHierarchyNodes(node.children),
      }
      return {
        ...nextNode,
        inlineExecutionReports: [...(node.inlineExecutionReports ?? [])].sort((left, right) =>
          compareExecutionReports(left, right, nextNode),
        ),
      }
    })
    .sort((left, right) => {
      const rankDiff = hierarchyNodeSortRank(left) - hierarchyNodeSortRank(right)
      if (rankDiff !== 0) return rankDiff
      return left.id.localeCompare(right.id, 'zh-CN', { numeric: true })
    })
}

function pruneHierarchyNodes(nodes: ResultHierarchyNode[]): ResultHierarchyNode[] {
  return nodes.flatMap((node) => {
    const nextNode = {
      ...node,
      children: pruneHierarchyNodes(node.children),
    }
    if (isPassGroupNode(nextNode) && !passGroupHasVisibleDifference(nextNode)) {
      return []
    }
    return [nextNode]
  })
}

function renumberVisiblePassGroups(nodes: ResultHierarchyNode[]): ResultHierarchyNode[] {
  const normalized = nodes.map((node) => ({
    ...node,
    children: renumberVisiblePassGroups(node.children),
  }))
  let visiblePassIndex = 0
  return normalized.map((node) => {
    if (isPassGroupNode(node)) {
      const title = `Pass ${visiblePassIndex}`
      visiblePassIndex += 1
      return { ...node, title }
    }
    return node
  })
}

function ResultHierarchyView(props: {
  result: JobResultResponse
  emptyDescription: string
  onReplay: (candidate: ReplayCandidate) => void
  quickReplayCandidateId: string | null
  onLoadSectionDetail: (sectionId: string) => void
  onLoadExecutionReportDetail: (reportId: string) => void
  detailLoadingIds: Set<string>
}) {
  const nodes = renumberVisiblePassGroups(pruneHierarchyNodes(buildResultHierarchy(props.result)))
  const replayCandidatesByGroupId = new Map(
    props.result.replay_candidates
      .filter((candidate) => candidate.group_id)
      .map((candidate) => [candidate.group_id as string, candidate]),
  )

  if (!nodes.length) {
    return <Empty description={props.emptyDescription} />
  }

  return (
    <Collapse
      items={nodes.map((node) => ({
        key: node.id,
        label: renderHierarchyHeader(
          node.title,
          nodeHeaderTags(node),
          renderReplayAction(
            replayCandidatesByGroupId.get(node.id),
            props.quickReplayCandidateId,
            props.onReplay,
          ),
        ),
        children: (
          <ResultHierarchyNodeView
            node={node}
            replayCandidatesByGroupId={replayCandidatesByGroupId}
            onReplay={props.onReplay}
            quickReplayCandidateId={props.quickReplayCandidateId}
            onLoadSectionDetail={props.onLoadSectionDetail}
            onLoadExecutionReportDetail={props.onLoadExecutionReportDetail}
            detailLoadingIds={props.detailLoadingIds}
          />
        ),
      }))}
    />
  )
}

function ResultHierarchyNodeView(props: {
  node: ResultHierarchyNode
  replayCandidatesByGroupId: Map<string, ReplayCandidate>
  onReplay: (candidate: ReplayCandidate) => void
  quickReplayCandidateId: string | null
  onLoadSectionDetail: (sectionId: string) => void
  onLoadExecutionReportDetail: (reportId: string) => void
  detailLoadingIds: Set<string>
}) {
  const { node } = props
  if (node.kind === 'section' && node.section) {
    return (
      <SectionRenderer
        section={node.section}
        onLoadDetail={props.onLoadSectionDetail}
        detailLoading={props.detailLoadingIds.has(`section:${node.section.id}`)}
      />
    )
  }
  if (node.kind === 'execution_report' && node.executionReport) {
    return (
      <ExecutionReportRenderer
        report={node.executionReport}
        onLoadDetail={props.onLoadExecutionReportDetail}
        detailLoading={props.detailLoadingIds.has(`report:${node.executionReport.id}`)}
      />
    )
  }
  if (isPassGroupNode(node)) {
    return (
      <LogicalPassRenderer
        node={node}
        onLoadSectionDetail={props.onLoadSectionDetail}
        onLoadExecutionReportDetail={props.onLoadExecutionReportDetail}
        detailLoadingIds={props.detailLoadingIds}
      />
    )
  }
  const hasInlineContent =
    !!node.summarySection ||
    !!node.inlineExecutionReports?.length ||
    node.children.length > 0
  return (
    <Flex vertical gap={16} className="hierarchy-group-content">
      {node.summarySection ? (
        <div className="pass-summary-block">
          <SectionRenderer
            section={node.summarySection}
            contextNode={node}
            onLoadDetail={props.onLoadSectionDetail}
            detailLoading={props.detailLoadingIds.has(`section:${node.summarySection.id}`)}
          />
        </div>
      ) : null}

      {node.children.length ? (
        <Collapse
          items={node.children.map((child) => ({
            key: child.id,
            label: renderHierarchyHeader(
              child.title,
              nodeHeaderTags(child),
              renderReplayAction(
                props.replayCandidatesByGroupId.get(child.id),
                props.quickReplayCandidateId,
                props.onReplay,
              ),
            ),
            children: (
              <ResultHierarchyNodeView
                node={child}
                replayCandidatesByGroupId={props.replayCandidatesByGroupId}
                onReplay={props.onReplay}
                quickReplayCandidateId={props.quickReplayCandidateId}
                onLoadSectionDetail={props.onLoadSectionDetail}
                onLoadExecutionReportDetail={props.onLoadExecutionReportDetail}
                detailLoadingIds={props.detailLoadingIds}
              />
            ),
          }))}
        />
      ) : null}

      {node.inlineExecutionReports?.length ? (
        <Flex vertical gap={12}>
          {node.inlineExecutionReports.map((report) => (
            <Card
              key={report.id}
              size="small"
              title={renderHierarchyHeader(report.core_id, executionReportHeaderTags(report))}
            >
              <ExecutionReportRenderer
                report={report}
                onLoadDetail={props.onLoadExecutionReportDetail}
                detailLoading={props.detailLoadingIds.has(`report:${report.id}`)}
              />
            </Card>
          ))}
        </Flex>
      ) : null}

      {!hasInlineContent ? <Empty description="这一层目前没有结果内容" /> : null}
    </Flex>
  )
}

function firstPresentText(...values: unknown[]) {
  const value = values.find(hasValue)
  if (!hasValue(value)) return '—'
  if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
    return formatStructuredScalar(value)
  }
  return JSON.stringify(value)
}

function passGroupSectionsByType(node: ResultHierarchyNode, reportTypes: string[]) {
  const allowed = new Set(reportTypes)
  return descendantSections(node).filter((section) => allowed.has(section.report_type))
}

function primaryDifferenceSectionsForPass(node: ResultHierarchyNode) {
  return passGroupSectionsByType(node, [
    'exception_removal',
    'exception_trigger',
    'exception_cause',
    'write_removal',
  ]).sort((left, right) => resultSectionSortRank(left.report_type) - resultSectionSortRank(right.report_type))
}

function localizationSectionsForPass(node: ResultHierarchyNode) {
  return passGroupSectionsByType(node, [
    'single_instruction_diff',
    'history_dependent_diff',
    'single_instruction_diff_failure',
    'history_dependent_diff_failure',
    'history_candidate',
  ]).sort((left, right) => left.id.localeCompare(right.id, 'zh-CN', { numeric: true }))
}

function observationProbeSectionsForPass(node: ResultHierarchyNode) {
  return passGroupSectionsByType(node, ['observation_probe']).sort((left, right) =>
    left.id.localeCompare(right.id, 'zh-CN', { numeric: true }),
  )
}

function testcaseSectionsForPass(node: ResultHierarchyNode) {
  return passGroupSectionsByType(node, ['testcase']).sort((left, right) =>
    left.id.localeCompare(right.id, 'zh-CN', { numeric: true }),
  )
}

function passCoreExecutionRows(node: ResultHierarchyNode) {
  const summaryRows = node.summarySection ? readCoreSummaryRows(node.summarySection.data) : []
  const directReports = directPassExecutionReports(node)
  const reportByCore = new Map(directReports.map((report) => [report.core_id, report]))
  const coreOrder = readCoreList(node.summarySection?.data ?? {})
  const coreIds = new Set<string>()
  for (const coreId of coreOrder) coreIds.add(coreId)
  for (const row of summaryRows) {
    const coreId = readCoreId(row)
    if (coreId && coreId !== '—') coreIds.add(coreId)
  }
  for (const report of directReports) coreIds.add(report.core_id)

  return [...coreIds]
    .map((coreId) => {
      const summary = summaryRows.find((row) => readCoreId(row) === coreId) ?? {}
      const report = reportByCore.get(coreId)
      const stats = report ? executionReportStats(report) : null
      return {
        core_id: coreId,
        executed_instruction_count: stats?.traceableRows ?? null,
        duration_seconds: summary.duration_seconds ?? null,
        exception_count: summary.exception_count ?? stats?.traceableExceptionRows ?? 0,
        write_instruction_count: summary.instructions_with_writes ?? stats?.traceableWriteRows ?? null,
        report,
      }
    })
    .sort((left, right) => {
      const leftRank = coreOrder.indexOf(left.core_id)
      const rightRank = coreOrder.indexOf(right.core_id)
      const normalizedLeft = leftRank === -1 ? Number.MAX_SAFE_INTEGER : leftRank
      const normalizedRight = rightRank === -1 ? Number.MAX_SAFE_INTEGER : rightRank
      if (normalizedLeft !== normalizedRight) return normalizedLeft - normalizedRight
      return left.core_id.localeCompare(right.core_id, 'zh-CN', { numeric: true })
    })
}

function passRemovedCount(sections: ResultSection[]) {
  return sections.reduce((total, section) => total + (numericCount(section.data.removed_count) ?? 0), 0)
}

function passOutputInstructionCount(sections: ResultSection[]) {
  for (const section of sections) {
    if (hasValue(section.data.final_test_instruction_count)) {
      return section.data.final_test_instruction_count
    }
  }
  return null
}

function LogicalPassRenderer(props: {
  node: ResultHierarchyNode
  onLoadSectionDetail: (sectionId: string) => void
  onLoadExecutionReportDetail: (reportId: string) => void
  detailLoadingIds: Set<string>
}) {
  const { node } = props
  const primaryDifferences = primaryDifferenceSectionsForPass(node)
  const primaryDifference = primaryDifferences[0] ?? null
  const localizationSections = localizationSectionsForPass(node)
  const observationSections = observationProbeSectionsForPass(node)
  const testcaseSections = testcaseSectionsForPass(node)
  const directReports = directPassExecutionReports(node)
  const directReportIds = new Set(directReports.map((report) => report.id))
  const derivedReports = descendantExecutionReports(node).filter((report) => !directReportIds.has(report.id))
  const coreRows = passCoreExecutionRows(node)
  const executedInstructionCount = passGroupExecutedInstructionCount(node)
  const inputInstructionCount = firstPresentText(
    node.summarySection?.data?.test_instruction_count,
    testcaseSections[0]?.data?.test_instruction_count,
    primaryDifference?.data?.original_test_instruction_count,
  )
  const outputInstructionCount = passOutputInstructionCount(primaryDifferences)
  const removedCount = passRemovedCount(primaryDifferences)
  const exceptionCount = node.summarySection ? executionStateExceptionCount(node.summarySection) : 0
  const differenceLabels = sortDifferenceTypeLabels(
    primaryDifferences.flatMap((section) => {
      const label = topLevelDifferenceTypeLabel(section.report_type)
      return label ? [label] : []
    }),
  )
  const localizationLabels = sortLocalizationTypeLabels(
    localizationSections.flatMap((section) => {
      const label = localizationTypeLabel(section)
      return label ? [label] : []
    }),
  )
  const observationLabels = sortLocalizationTypeLabels(
    observationSections.map((section) => observationProbeOutcomeLabel(section.data)),
  )
  const autoDetailSections = [...primaryDifferences, ...localizationSections, ...observationSections].filter(
    shouldAutoLoadSectionDetail,
  )
  const [autoRequestedSectionIds, setAutoRequestedSectionIds] = useState<Set<string>>(() => new Set())

  useEffect(() => {
    const pendingSections = autoDetailSections.filter(
      (section) =>
        !autoRequestedSectionIds.has(section.id) &&
        !props.detailLoadingIds.has(`section:${section.id}`),
    )
    if (pendingSections.length === 0) return
    setAutoRequestedSectionIds((current) => {
      const next = new Set(current)
      for (const section of pendingSections) {
        next.add(section.id)
      }
      return next
    })
    for (const section of pendingSections) {
      props.onLoadSectionDetail(section.id)
    }
  }, [autoDetailSections, autoRequestedSectionIds, props])

  const debugItems = [
    testcaseSections.length
      ? {
          key: `${node.id}-debug-testcase`,
          label: `测试用例产物 (${testcaseSections.length})`,
          children: (
            <Flex vertical gap={12}>
              {testcaseSections.map((section) => (
                <Card key={section.id} size="small" title={sectionDisplayTitle(section)}>
                  <SectionRenderer
                    section={section}
                    onLoadDetail={props.onLoadSectionDetail}
                    detailLoading={props.detailLoadingIds.has(`section:${section.id}`)}
                  />
                </Card>
              ))}
            </Flex>
          ),
        }
      : null,
    derivedReports.length
      ? {
          key: `${node.id}-debug-derived-reports`,
          label: `定位/判定执行产物 (${derivedReports.length})`,
          children: (
            <Flex vertical gap={12}>
              {derivedReports.map((report) => (
                <Card
                  key={report.id}
                  size="small"
                  title={renderHierarchyHeader(report.title, executionReportHeaderTags(report))}
                >
                  <ExecutionReportRenderer
                    report={report}
                    onLoadDetail={props.onLoadExecutionReportDetail}
                    detailLoading={props.detailLoadingIds.has(`report:${report.id}`)}
                  />
                </Card>
              ))}
            </Flex>
          ),
        }
      : null,
  ].filter((item): item is NonNullable<typeof item> => !!item)

  return (
    <Flex vertical gap={16} className="logical-pass-view">
      <Card size="small" title="概览">
        <Descriptions size="small" column={3}>
          <Descriptions.Item label="执行指令数">
            {executedInstructionCount ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="输入测试长度">{inputInstructionCount}</Descriptions.Item>
          <Descriptions.Item label="输出测试长度">
            {outputInstructionCount ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="移除指令数">{removedCount || '—'}</Descriptions.Item>
          <Descriptions.Item label="核心数">{coreRows.length || '—'}</Descriptions.Item>
          <Descriptions.Item label="异常数">{exceptionCount}</Descriptions.Item>
          <Descriptions.Item label="差异类型" span={3}>
            {differenceLabels.length ? differenceLabels.join(' / ') : '—'}
          </Descriptions.Item>
          <Descriptions.Item label="定位" span={3}>
            {[...localizationLabels, ...observationLabels].length
              ? [...localizationLabels, ...observationLabels].join(' / ')
              : '—'}
          </Descriptions.Item>
        </Descriptions>
      </Card>

      <Card size="small" title="核心执行">
        <Table
          size="small"
          rowKey={(row: any) => row.core_id}
          pagination={false}
          columns={[
            { title: '核心', dataIndex: 'core_id' },
            {
              title: '执行指令数',
              dataIndex: 'executed_instruction_count',
              render: (value: number | null) => value ?? '—',
            },
            {
              title: '执行时长(s)',
              dataIndex: 'duration_seconds',
              render: (value: number | null) =>
                value !== null && value !== undefined ? value.toFixed(3) : '—',
            },
            { title: '异常数', dataIndex: 'exception_count' },
            {
              title: '写指令数',
              dataIndex: 'write_instruction_count',
              render: (value: number | null) => value ?? '—',
            },
          ]}
          dataSource={coreRows}
        />
      </Card>

      {primaryDifference ? (
        <Card
          size="small"
          title={differenceLabels.length ? differenceLabels.join(' / ') : sectionDisplayTitle(primaryDifference)}
        >
          <SectionRenderer
            section={primaryDifference}
            contextNode={node}
            onLoadDetail={props.onLoadSectionDetail}
            detailLoading={props.detailLoadingIds.has(`section:${primaryDifference.id}`)}
            autoLoadDetail={shouldAutoLoadSectionDetail(primaryDifference)}
            compact
          />
        </Card>
      ) : (
        <Alert type="info" showIcon message="这个 pass 没有可展示的异常差异或写入差异" />
      )}

      {localizationSections.length || observationSections.length ? (
        <Collapse
          size="small"
          items={[
            localizationSections.length
              ? {
                  key: `${node.id}-localization`,
                  label: `定位依据 (${localizationSections.length})`,
                  children: (
                    <Flex vertical gap={12}>
                      {localizationSections.map((section) => (
                        <Card key={section.id} size="small" title={sectionDisplayTitle(section)}>
                          <SectionRenderer
                            section={section}
                            contextNode={node}
                            onLoadDetail={props.onLoadSectionDetail}
                            detailLoading={props.detailLoadingIds.has(`section:${section.id}`)}
                            autoLoadDetail={shouldAutoLoadSectionDetail(section)}
                            compact
                          />
                        </Card>
                      ))}
                    </Flex>
                  ),
                }
              : null,
            observationSections.length
              ? {
                  key: `${node.id}-classification`,
                  label: `差异性质判定 (${observationLabels.join(' / ')})`,
                  children: (
                    <Flex vertical gap={12}>
                      {observationSections.map((section) => (
                        <Card key={section.id} size="small" title={observationProbeOutcomeLabel(section.data)}>
                          <SectionRenderer
                            section={section}
                            contextNode={node}
                            onLoadDetail={props.onLoadSectionDetail}
                            detailLoading={props.detailLoadingIds.has(`section:${section.id}`)}
                            autoLoadDetail={shouldAutoLoadSectionDetail(section)}
                            compact
                          />
                        </Card>
                      ))}
                    </Flex>
                  ),
                }
              : null,
          ].filter((item): item is NonNullable<typeof item> => !!item)}
        />
      ) : null}

      {debugItems.length ? (
        <Collapse size="small" items={[{ key: `${node.id}-debug`, label: '调试产物', children: <Collapse size="small" items={debugItems} /> }]} />
      ) : null}
    </Flex>
  )
}

function RangeField(props: {
  label: string
  value: [number, number]
  onChange: (next: [number, number]) => void
  min?: number
  max?: number
  step?: number
  className?: string
}) {
  const { label, value, onChange, min, max, step, className } = props
  return (
    <Form.Item label={label} className={className}>
      <div className="range-input-row">
        <InputNumber
          style={{ width: '100%' }}
          min={min}
          max={max}
          step={step}
          value={value[0]}
          onChange={(nextValue) => onChange([nextValue ?? value[0], value[1]])}
        />
        <InputNumber
          style={{ width: '100%' }}
          min={min}
          max={max}
          step={step}
          value={value[1]}
          onChange={(nextValue) => onChange([value[0], nextValue ?? value[1]])}
        />
      </div>
    </Form.Item>
  )
}

type AlignmentChoice = 'aligned' | 'unalign'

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
  availableExtensions: string[]
  perCoreExtensions: DiffSpikeExtensionSummary[]
  unsupportedConfiguredExtensions: string[]
}

function nextGeneratedSeed() {
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    return crypto.getRandomValues(new Uint32Array(1))[0]
  }
  return Math.floor(Math.random() * 0xffff_ffff)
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

function availableTargetPlugins(
  plugins: PluginSummary[],
  runnerScope: 'diff' | 'diff-spike',
) {
  return runnerScope === 'diff-spike'
    ? plugins.filter((plugin) => plugin.core_id !== 'spike')
    : plugins
}

function configuredTargetCoreIds(
  draft: ExperimentConfig,
  runnerScope: 'diff' | 'diff-spike',
) {
  const values = Array.from(new Set(draft.cores.selected.map((value) => value.trim()).filter(Boolean)))
  return runnerScope === 'diff-spike' ? values.filter((value) => value !== 'spike') : values
}

function computeCapabilityPlan(
  draft: ExperimentConfig,
  runnerScope: 'diff' | 'diff-spike',
  plugins: PluginSummary[],
): CapabilityPlan {
  const targetPlugins = availableTargetPlugins(plugins, runnerScope)
  const spikePlugin = plugins.find((plugin) => plugin.core_id === 'spike')
  const spikeReason =
    runnerScope === 'diff-spike'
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
  const selectedCoreIds = configuredTargetCoreIds(draft, runnerScope)
  const incompatibleSelected = selectedCoreIds
    .map((coreId) => {
      const entry = coreEntries.find((candidate) => candidate.coreId === coreId)
      if (entry && entry.compatible) return null
      if (entry) {
        return { coreId, reason: entry.reason ?? '当前配置不兼容' }
      }
      if (runnerScope === 'diff-spike' && coreId === 'spike') {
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
    runnerScope === 'diff'
      ? explicitSelection
        ? incompatibleSelected.length === 0 && compatibleSelected.length > 0
        : compatibleCoreIds.length > 0
      : !spikeReason && (explicitSelection ? compatibleSelected.length > 0 : compatibleCoreIds.length > 0)
  const effectiveCoreIds =
    runnerScope === 'diff'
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
  const spikeAvailableExtensions =
    runnerScope === 'diff-spike'
      ? sortExtensions(
          filterExtensionsForFloatMode(
            extensionsForCore(spikePlugin, currentIsa),
            draft.testcase_config.float_extension,
          ),
        )
      : []
  const perCoreExtensions =
    runnerScope === 'diff-spike'
      ? effectiveCoreIds.map((coreId) => {
          const target = plugins.find((plugin) => plugin.core_id === coreId)
          const values = intersectExtensions([extensionsForCore(target, currentIsa), spikeAvailableExtensions])
          return { coreId, extensions: sortExtensions(values) }
        })
      : []
  const availableExtensions =
    runnerScope === 'diff'
      ? sortExtensions(
          filterExtensionsForFloatMode(
            intersectExtensions(
              effectiveCoreIds.map((coreId) =>
                extensionsForCore(
                  plugins.find((plugin) => plugin.core_id === coreId),
                  currentIsa,
                ),
              ),
            ),
            draft.testcase_config.float_extension,
          ),
        )
      : spikeAvailableExtensions
  const unsupportedConfiguredExtensions = Object.keys(draft.testcase_config.extension_counts)
    .filter((extension) => !availableExtensions.includes(extension))
    .sort((left, right) => left.localeCompare(right, 'zh-CN', { numeric: true }))

  return {
    canRun,
    spikeReason,
    coreEntries,
    compatibleCoreIds,
    incompatibleSelected,
    effectiveCoreIds,
    availableExtensions,
    perCoreExtensions,
    unsupportedConfiguredExtensions,
  }
}

function ExtensionCountEditor(props: {
  values: Record<string, number>
  availableExtensions: string[]
  unsupportedExtensions: string[]
  runnerScope: 'diff' | 'diff-spike'
  onChange: (next: Record<string, number>) => void
}) {
  const { values, onChange, availableExtensions, unsupportedExtensions, runnerScope } = props
  const [newKey, setNewKey] = useState('')
  const [newValue, setNewValue] = useState<number | null>(20)
  const unsupportedSet = new Set(unsupportedExtensions)
  const entries = Object.entries(values).sort(([left], [right]) => {
    const leftUnsupported = unsupportedSet.has(left)
    const rightUnsupported = unsupportedSet.has(right)
    if (leftUnsupported !== rightUnsupported) {
      return leftUnsupported ? 1 : -1
    }
    return left.localeCompare(right)
  })
  const addableExtensions = availableExtensions.filter((extension) => !(extension in values))
  const supportedEntries = entries.filter(([extension]) => !unsupportedSet.has(extension))
  const hiddenEntries = entries.filter(([extension]) => unsupportedSet.has(extension))
  const availableCountLabel =
    runnerScope === 'diff-spike' ? '项 Spike 可配置扩展' : '项当前可配置扩展'
  const supportedCountLabel =
    runnerScope === 'diff-spike' ? '项 Spike 支持' : '项当前会生效'
  const unsupportedCountLabel =
    runnerScope === 'diff-spike' ? '项 Spike 不支持' : '项当前不会使用'
  const unsupportedNote =
    runnerScope === 'diff-spike' ? 'Spike 不支持' : '当前核心组合不会使用'
  const unsupportedTooltip =
    runnerScope === 'diff-spike'
      ? '这里仅按 spike 自身能力筛选，不考虑目标核心；标记出来的是你当前配置里超出 spike 支持范围的扩展。'
      : '这份内置模板是通用模板，会预填比当前核心组合更宽的扩展集合；真正运行时只会使用共同扩展。'
  const availableListLabel =
    runnerScope === 'diff-spike' ? '查看 Spike 扩展列表' : '查看共同扩展列表'
  const removeUnsupportedLabel =
    runnerScope === 'diff-spike' ? '移除 Spike 不支持的扩展' : '移除当前不会使用的扩展'
  const emptyMessage =
    runnerScope === 'diff-spike'
      ? 'Spike 在当前配置下没有可配置扩展。'
      : '当前核心组合没有共同可配置扩展。'
  const noSupportedConfiguredMessage =
    runnerScope === 'diff-spike'
      ? '当前配置里没有 Spike 会使用的扩展。'
      : '当前配置里没有会被当前核心组合使用的扩展。'
  const hiddenSectionLabel =
    runnerScope === 'diff-spike'
      ? `Spike 不支持的已配置扩展（${hiddenEntries.length}）`
      : `当前核心组合不会使用的已配置扩展（${hiddenEntries.length}）`

  function updateCount(extension: string, current: number, nextValue: number | null) {
    onChange({
      ...values,
      [extension]: nextValue ?? current,
    })
  }

  function removeExtension(extension: string) {
    const next = { ...values }
    delete next[extension]
    onChange(next)
  }

  function removeUnsupportedExtensions() {
    const next = Object.fromEntries(
      Object.entries(values).filter(([extension]) => !unsupportedSet.has(extension)),
    )
    onChange(next)
  }

  function renderExtensionGrid(rows: [string, number][], supported: boolean) {
    return (
      <div className="extension-grid">
        {rows.map(([extension, count]) => (
          <div
            key={extension}
            className={supported ? 'extension-card' : 'extension-card extension-card-muted'}
          >
            <div className="extension-card-meta">
              <Text className="extension-name">{extension}</Text>
              {supported ? null : (
                <Text type="secondary" className="extension-card-note">
                  {unsupportedNote}
                </Text>
              )}
            </div>
            <div className="extension-card-controls">
              <InputNumber
                min={0}
                className="extension-count-input"
                value={count}
                onChange={(nextValue) => updateCount(extension, count, nextValue)}
              />
              <Button
                danger
                type="text"
                icon={<DeleteOutlined />}
                onClick={() => removeExtension(extension)}
              />
            </div>
          </div>
        ))}
      </div>
    )
  }

  return (
    <Form.Item label="扩展计数" className="field-span-full">
      {availableExtensions.length > 0 ? (
        <Flex wrap gap={8} className="extension-summary">
          <Tag color="blue">
            {availableExtensions.length} {availableCountLabel}
          </Tag>
          <Tag color="green">
            {supportedEntries.length} {supportedCountLabel}
          </Tag>
          {hiddenEntries.length > 0 ? (
            <Tooltip title={unsupportedTooltip}>
              <Tag color="orange">
                {hiddenEntries.length} {unsupportedCountLabel}
              </Tag>
            </Tooltip>
          ) : null}
          <Tooltip
            title={
              <Flex wrap gap={4} className="extension-tooltip-list">
                {availableExtensions.map((extension) => (
                  <Tag key={extension}>{extension}</Tag>
                ))}
              </Flex>
            }
          >
            <Tag bordered={false} color="processing">
              {availableListLabel}
            </Tag>
          </Tooltip>
          {hiddenEntries.length > 0 ? (
            <Button size="small" onClick={removeUnsupportedExtensions}>
              {removeUnsupportedLabel}
            </Button>
          ) : null}
        </Flex>
      ) : (
        <Alert
          type="info"
          showIcon
          style={{ marginBottom: 12 }}
          message={emptyMessage}
        />
      )}
      <div className="extension-editor">
        <div className="extension-add-row">
          <Select
            value={newKey}
            placeholder="选择扩展"
            options={addableExtensions.map((extension) => ({
              label: extension,
              value: extension,
            }))}
            onChange={(value) => setNewKey(value)}
          />
          <InputNumber
            min={0}
            style={{ width: '100%' }}
            value={newValue ?? undefined}
            onChange={(value) => setNewValue(value ?? null)}
          />
          <Button
            type="dashed"
            icon={<PlusOutlined />}
            disabled={!newKey}
            onClick={() => {
              const normalizedKey = newKey.trim()
              if (!normalizedKey || newValue === null) return
              onChange({
                ...values,
                [normalizedKey]: newValue,
              })
              setNewKey('')
              setNewValue(20)
            }}
          />
        </div>
        {supportedEntries.length > 0 ? (
          renderExtensionGrid(supportedEntries, true)
        ) : (
          <Alert
            type="warning"
            showIcon
            message={noSupportedConfiguredMessage}
          />
        )}
        {hiddenEntries.length > 0 ? (
          <Collapse
            size="small"
            items={[
              {
                key: 'hidden-configured-extensions',
                label: hiddenSectionLabel,
                children: renderExtensionGrid(hiddenEntries, false),
              },
            ]}
          />
        ) : null}
      </div>
    </Form.Item>
  )
}

function ExperimentEditor(props: {
  draft: ExperimentConfig
  plugins: PluginSummary[]
  runnerScope: 'diff' | 'diff-spike'
  coreSelectionLabel?: string
  coreSelectionHelp?: React.ReactNode
  onMutate: (mutator: (next: ExperimentConfig) => void) => void
}) {
  const { draft, plugins, coreSelectionHelp, coreSelectionLabel, onMutate, runnerScope } = props
  const randomConfig = draft.testcase_config.random_config
  const hartConfig = draft.testcase_config.hart_config
  const syncConfig =
    hartConfig.kind === 'multi' ? hartConfig.sync : defaultMulticoreSyncConfig()
  const showDiffRunner = runnerScope === 'diff'
  const showDiffSpikeRunner = runnerScope === 'diff-spike'
  const capabilityPlan = computeCapabilityPlan(draft, runnerScope, plugins)

  function draftIsRunnableWith(mutator: (next: ExperimentConfig) => void) {
    if (plugins.length === 0) return true
    const next = normalizeExperiment(cloneExperiment(draft))
    mutator(next)
    return computeCapabilityPlan(next, runnerScope, plugins).canRun
  }

  const isaBaseOptions = [
    {
      label: 'RV32',
      value: 'Rv32',
      disabled:
        draft.testcase_config.isa_base !== 'Rv32' &&
        !draftIsRunnableWith((next) => {
          next.testcase_config.isa_base = 'Rv32'
        }),
    },
    {
      label: 'RV64',
      value: 'Rv64',
      disabled:
        draft.testcase_config.isa_base !== 'Rv64' &&
        !draftIsRunnableWith((next) => {
          next.testcase_config.isa_base = 'Rv64'
        }),
    },
  ]
  const floatExtensionOptions = [
    {
      label: 'none',
      value: 'none',
      disabled:
        draft.testcase_config.float_extension !== 'none' &&
        !draftIsRunnableWith((next) => {
          next.testcase_config.float_extension = 'none'
        }),
    },
    {
      label: 'f',
      value: 'f',
      disabled:
        draft.testcase_config.float_extension !== 'f' &&
        !draftIsRunnableWith((next) => {
          next.testcase_config.float_extension = 'f'
        }),
    },
    {
      label: 'fd',
      value: 'fd',
      disabled:
        draft.testcase_config.float_extension !== 'fd' &&
        !draftIsRunnableWith((next) => {
          next.testcase_config.float_extension = 'fd'
        }),
    },
  ]
  const hartModeOptions = [
    {
      label: '单核',
      value: 'single',
      disabled:
        hartConfig.kind !== 'single' &&
        !draftIsRunnableWith((next) => {
          next.testcase_config.hart_config = { kind: 'single' }
        }),
    },
    {
      label: '多核',
      value: 'multi',
      disabled:
        hartConfig.kind !== 'multi' &&
        !draftIsRunnableWith((next) => {
          next.testcase_config.hart_config = {
            kind: 'multi',
            hart_count: 2,
            sync: defaultMulticoreSyncConfig(),
          }
        }),
    },
  ]
  const alignmentOptions = [
    {
      label: 'align（只对齐访问）',
      value: 'aligned',
      disabled:
        draft.testcase_config.unaligned_access_required !== false &&
        !draftIsRunnableWith((next) => {
          next.testcase_config.unaligned_access_required = false
        }),
    },
    {
      label: 'unalign（允许非对齐访问）',
      value: 'unalign',
      disabled:
        draft.testcase_config.unaligned_access_required !== true &&
        !draftIsRunnableWith((next) => {
          next.testcase_config.unaligned_access_required = true
        }),
    },
  ]
  const coverageOptions = [
    {
      label: 'off',
      value: 'off',
      disabled:
        draft.reporting.coverage_collection !== 'off' &&
        !draftIsRunnableWith((next) => {
          next.reporting.coverage_collection = 'off'
        }),
    },
    {
      label: 'light',
      value: 'light',
      disabled:
        draft.reporting.coverage_collection !== 'light' &&
        !draftIsRunnableWith((next) => {
          next.reporting.coverage_collection = 'light'
        }),
    },
    {
      label: 'full',
      value: 'full',
      disabled:
        draft.reporting.coverage_collection !== 'full' &&
        !draftIsRunnableWith((next) => {
          next.reporting.coverage_collection = 'full'
        }),
    },
  ]
  const coreOptions = capabilityPlan.coreEntries.map((entry) => ({
    label: entry.compatible ? entry.coreId : `${entry.coreId} · ${entry.reason}`,
    value: entry.coreId,
    disabled: !entry.compatible,
  }))
  const collapseItems = [
    {
      key: 'testcase',
      label: 'Testcase / 基本工作负载',
      children: (
        <div className="editor-section-grid">
          <Form.Item label="ISA Base">
            <Select
              value={draft.testcase_config.isa_base}
              options={isaBaseOptions}
              onChange={(value: IsaBase) =>
                onMutate((next) => {
                  next.testcase_config.isa_base = value
                })
              }
            />
          </Form.Item>
          <Form.Item label="浮点扩展">
            <Select
              value={draft.testcase_config.float_extension}
              options={floatExtensionOptions}
              onChange={(value: FloatExtension) =>
                onMutate((next) => {
                  next.testcase_config.float_extension = value
                })
              }
            />
          </Form.Item>
          <Form.Item label="Hart 模式">
            <Select
              value={hartConfig.kind}
              options={hartModeOptions}
              onChange={(value: 'single' | 'multi') =>
                onMutate((next) => {
                  next.testcase_config.hart_config =
                    value === 'multi'
                      ? { kind: 'multi', hart_count: 2, sync: defaultMulticoreSyncConfig() }
                      : { kind: 'single' }
                })
              }
            />
          </Form.Item>
          {hartConfig.kind === 'multi' ? (
            <Form.Item label="Hart 数量">
              <InputNumber
                min={2}
                max={64}
                precision={0}
                style={{ width: '100%' }}
                value={hartConfig.hart_count}
                onChange={(value) =>
                  onMutate((next) => {
                    if (next.testcase_config.hart_config.kind === 'multi') {
                      next.testcase_config.hart_config.hart_count = value ?? 2
                    }
                  })
                }
              />
            </Form.Item>
          ) : null}
          <Form.Item label="Testcase Seed">
            <Flex gap={8}>
              <InputNumber
                style={{ width: '100%' }}
                value={draft.testcase_config.seed ?? undefined}
                onChange={(value) =>
                  onMutate((next) => {
                    next.testcase_config.seed = value ?? null
                  })
                }
              />
              <Button
                onClick={() =>
                  onMutate((next) => {
                    next.testcase_config.seed = nextGeneratedSeed()
                  })
                }
              >
                生成
              </Button>
            </Flex>
          </Form.Item>
          <Form.Item label="内存大小">
            <InputNumber
              min={1}
              style={{ width: '100%' }}
              value={draft.testcase_config.mem_size}
              onChange={(value) =>
                onMutate((next) => {
                  next.testcase_config.mem_size = value ?? next.testcase_config.mem_size
                })
              }
            />
          </Form.Item>
          <Form.Item label="访存对齐模式">
            <Select
              value={
                draft.testcase_config.unaligned_access_required ? 'unalign' : 'aligned'
              }
              options={alignmentOptions}
              onChange={(value: AlignmentChoice) =>
                onMutate((next) => {
                  next.testcase_config.unaligned_access_required = value === 'unalign'
                })
              }
            />
          </Form.Item>
          <ExtensionCountEditor
            values={draft.testcase_config.extension_counts}
            availableExtensions={capabilityPlan.availableExtensions}
            unsupportedExtensions={capabilityPlan.unsupportedConfiguredExtensions}
            runnerScope={runnerScope}
            onChange={(nextValue) =>
              onMutate((next) => {
                next.testcase_config.extension_counts = nextValue
              })
            }
          />
        </div>
      ),
    },
    {
      key: 'random',
      label: 'Random 生成参数',
      children: (
        <div className="editor-section-grid">
          <Form.Item label="边界值概率">
            <InputNumber
              min={0}
              max={1}
              step={0.01}
              style={{ width: '100%' }}
              value={randomConfig.edge_case_probability}
              onChange={(value) =>
                onMutate((next) => {
                  next.testcase_config.random_config.edge_case_probability =
                    value ?? next.testcase_config.random_config.edge_case_probability
                })
              }
            />
          </Form.Item>
          <Form.Item label="fflags 回读">
            <Checkbox
              checked={randomConfig.append_fflags_readback}
              onChange={(event) =>
                onMutate((next) => {
                  next.testcase_config.random_config.append_fflags_readback =
                    event.target.checked
                })
              }
            >
              在浮点指令后追加 fflags 回读
            </Checkbox>
          </Form.Item>
          <RangeField
            label="访存基地址范围"
            value={randomConfig.memory_access_config.memory_base_address_range}
            onChange={(nextValue) =>
              onMutate((next) => {
                next.testcase_config.random_config.memory_access_config.memory_base_address_range =
                  nextValue
              })
            }
            className="field-span-2"
          />
          <RangeField
            label="访存偏移立即数范围"
            value={randomConfig.memory_access_config.memory_offset_immediate_range}
            onChange={(nextValue) =>
              onMutate((next) => {
                next.testcase_config.random_config.memory_access_config.memory_offset_immediate_range =
                  nextValue
              })
            }
          />
          <RangeField
            label="访存基址寄存器范围"
            value={randomConfig.memory_access_config.memory_base_register_number_range}
            onChange={(nextValue) =>
              onMutate((next) => {
                next.testcase_config.random_config.memory_access_config.memory_base_register_number_range =
                  nextValue
              })
            }
            min={0}
            max={31}
          />
          <RangeField
            label="整数寄存器范围"
            value={randomConfig.register_operand_config.integer_register_number_range}
            onChange={(nextValue) =>
              onMutate((next) => {
                next.testcase_config.random_config.register_operand_config.integer_register_number_range =
                  nextValue
              })
            }
            min={0}
            max={31}
          />
          <RangeField
            label="只记录、不比较的整数结果范围"
            value={
              randomConfig.register_operand_config.record_only_integer_register_number_range
            }
            onChange={(nextValue) =>
              onMutate((next) => {
                next.testcase_config.random_config.register_operand_config.record_only_integer_register_number_range =
                  nextValue
              })
            }
            min={5}
            max={31}
          />
          <RangeField
            label="浮点寄存器范围"
            value={randomConfig.register_operand_config.floating_point_register_number_range}
            onChange={(nextValue) =>
              onMutate((next) => {
                next.testcase_config.random_config.register_operand_config.floating_point_register_number_range =
                  nextValue
              })
            }
            min={0}
            max={31}
          />
          <RangeField
            label="向量寄存器范围"
            value={randomConfig.register_operand_config.vector_register_number_range}
            onChange={(nextValue) =>
              onMutate((next) => {
                next.testcase_config.random_config.register_operand_config.vector_register_number_range =
                  nextValue
              })
            }
            min={0}
            max={31}
          />
          <Form.Item label="CSR 采样开关" className="field-span-2">
            <div className="checkbox-grid">
              {csrToggleFields.map((field) => (
                <Checkbox
                  key={field.key}
                  checked={randomConfig.csr_selection_config[field.key]}
                  onChange={(event) =>
                    onMutate((next) => {
                      next.testcase_config.random_config.csr_selection_config[field.key] =
                        event.target.checked
                    })
                  }
                >
                  {field.label}
                </Checkbox>
              ))}
            </div>
          </Form.Item>
        </div>
      ),
    },
    {
      key: 'hart',
      label: '多 Hart 交互参数',
      children:
        hartConfig.kind === 'multi' ? (
          <div className="editor-section-grid">
            <Form.Item label="Hart 交互图" className="field-span-2">
              <Checkbox.Group
                value={syncConfig.interaction_graphs}
                options={[
                  { label: '环形', value: 'Ring' },
                  { label: 'Hart 0 星形', value: 'Star' },
                  { label: '全连接', value: 'AllPairs' },
                  { label: '随机连通树', value: 'RandomConnected' },
                ]}
                onChange={(values) =>
                  onMutate((next) => {
                    if (next.testcase_config.hart_config.kind === 'multi') {
                      next.testcase_config.hart_config.sync.interaction_graphs = values as (
                        | 'Ring'
                        | 'Star'
                        | 'AllPairs'
                        | 'RandomConnected'
                      )[]
                    }
                  })
                }
              />
            </Form.Item>
            <Form.Item label="交互槽比例">
              <InputNumber
                min={0}
                max={1}
                step={0.01}
                style={{ width: '100%' }}
                value={syncConfig.interaction_slot_ratio}
                onChange={(value) =>
                  onMutate((next) => {
                    if (next.testcase_config.hart_config.kind === 'multi') {
                      next.testcase_config.hart_config.sync.interaction_slot_ratio =
                        value ?? next.testcase_config.hart_config.sync.interaction_slot_ratio
                    }
                  })
                }
              />
            </Form.Item>
            <Form.Item label="共享地址比例">
              <InputNumber
                min={0}
                max={1}
                step={0.01}
                style={{ width: '100%' }}
                value={syncConfig.shared_address_ratio}
                onChange={(value) =>
                  onMutate((next) => {
                    if (next.testcase_config.hart_config.kind === 'multi') {
                      next.testcase_config.hart_config.sync.shared_address_ratio =
                        value ?? next.testcase_config.hart_config.sync.shared_address_ratio
                    }
                  })
                }
              />
            </Form.Item>
            <Form.Item label="跨 hart 本地寄存器号相关比例">
              <InputNumber
                min={0}
                max={1}
                step={0.01}
                style={{ width: '100%' }}
                value={syncConfig.correlated_register_slot_ratio}
                onChange={(value) =>
                  onMutate((next) => {
                    if (next.testcase_config.hart_config.kind === 'multi') {
                      next.testcase_config.hart_config.sync.correlated_register_slot_ratio =
                        value ??
                        next.testcase_config.hart_config.sync.correlated_register_slot_ratio
                    }
                  })
                }
              />
            </Form.Item>
            <Form.Item label="交互目标有界会合比例">
              <InputNumber
                min={0}
                max={1}
                step={0.01}
                style={{ width: '100%' }}
                value={syncConfig.coupled_target_rendezvous_ratio}
                onChange={(value) =>
                  onMutate((next) => {
                    if (next.testcase_config.hart_config.kind === 'multi') {
                      next.testcase_config.hart_config.sync.coupled_target_rendezvous_ratio =
                        value ??
                        next.testcase_config.hart_config.sync.coupled_target_rendezvous_ratio
                    }
                  })
                }
              />
            </Form.Item>
            <Form.Item label="共享内存地址关系" className="field-span-2">
              <Checkbox.Group
                value={syncConfig.address_topologies}
                options={[
                  { label: '完全相同地址', value: 'SameAddress' },
                  { label: '同一缓存行不同地址', value: 'SameCacheLine' },
                  { label: '不同缓存行', value: 'DifferentCacheLine' },
                ]}
                onChange={(values) =>
                  onMutate((next) => {
                    if (next.testcase_config.hart_config.kind === 'multi') {
                      next.testcase_config.hart_config.sync.address_topologies = values as (
                        | 'SameAddress'
                        | 'SameCacheLine'
                        | 'DifferentCacheLine'
                      )[]
                    }
                  })
                }
              />
            </Form.Item>
            <RangeField
              label="独立块长度范围"
              value={syncConfig.independent_block_len_range}
              onChange={(nextValue) =>
                onMutate((next) => {
                  if (next.testcase_config.hart_config.kind === 'multi') {
                    next.testcase_config.hart_config.sync.independent_block_len_range = nextValue
                  }
                })
              }
              min={1}
            />
            <RangeField
              label="交互块长度范围"
              value={syncConfig.interaction_block_len_range}
              onChange={(nextValue) =>
                onMutate((next) => {
                  if (next.testcase_config.hart_config.kind === 'multi') {
                    next.testcase_config.hart_config.sync.interaction_block_len_range = nextValue
                  }
                })
              }
              min={1}
            />
            <RangeField
              label="轮询/重试预算范围"
              value={syncConfig.poll_budget_range}
              onChange={(nextValue) =>
                onMutate((next) => {
                  if (next.testcase_config.hart_config.kind === 'multi') {
                    next.testcase_config.hart_config.sync.poll_budget_range = nextValue
                  }
                })
              }
              min={1}
            />
            <Form.Item label="聚焦交互序列">
              <Checkbox
                checked={syncConfig.prefer_focused_sequences}
                onChange={(event) =>
                  onMutate((next) => {
                    if (next.testcase_config.hart_config.kind === 'multi') {
                      next.testcase_config.hart_config.sync.prefer_focused_sequences =
                        event.target.checked
                    }
                  })
                }
              >
                优先构造更聚焦的交互序列
              </Checkbox>
            </Form.Item>
          </div>
        ) : (
          <Alert type="info" showIcon message="当前是单核 workload，切换成多核后这里才可配置。" />
        ),
    },
  ]

  if (showDiffRunner) {
    collapseItems.push({
      key: 'runner-diff',
      label: 'Diff Runner',
      children: (
        <div className="editor-section-grid">
          <Form.Item label="Runner Seed">
            <Flex gap={8}>
              <InputNumber
                style={{ width: '100%' }}
                value={draft.runner.seed ?? undefined}
                onChange={(value) =>
                  onMutate((next) => {
                    next.runner.seed = value ?? null
                  })
                }
              />
              <Button
                onClick={() =>
                  onMutate((next) => {
                    next.runner.seed = nextGeneratedSeed()
                  })
                }
              >
                生成
              </Button>
            </Flex>
          </Form.Item>
          <Form.Item label="Max Cases">
            <InputNumber
              min={1}
              style={{ width: '100%' }}
              value={draft.runner.diff?.max_cases}
              onChange={(value) =>
                onMutate((next) => {
                  next.runner.diff ||= defaultDiffRunnerConfig()
                  next.runner.diff.max_cases =
                    value ?? next.runner.diff.max_cases
                })
              }
            />
          </Form.Item>
          <Form.Item label="Max Reduction Rounds">
            <InputNumber
              min={1}
              style={{ width: '100%' }}
              value={draft.runner.diff?.max_reduction_rounds}
              onChange={(value) =>
                onMutate((next) => {
                  next.runner.diff ||= defaultDiffRunnerConfig()
                  next.runner.diff.max_reduction_rounds =
                    value ?? next.runner.diff.max_reduction_rounds
                })
              }
            />
          </Form.Item>
          <Form.Item label="History-Dependent Diff Min Test Instructions">
            <InputNumber
              min={1}
              style={{ width: '100%' }}
              value={draft.runner.diff?.history_dependent_diff_min_test_instructions}
              onChange={(value) =>
                onMutate((next) => {
                  next.runner.diff ||= defaultDiffRunnerConfig()
                  next.runner.diff.history_dependent_diff_min_test_instructions =
                    value ?? next.runner.diff.history_dependent_diff_min_test_instructions
                })
              }
            />
          </Form.Item>
        </div>
      ),
    })
  }

  if (showDiffSpikeRunner) {
    collapseItems.push({
      key: 'runner-diff-spike',
      label: 'Diff Spike Runner',
      children: (
        <div className="editor-section-grid">
          <Form.Item label="Runner Seed">
            <Flex gap={8}>
              <InputNumber
                style={{ width: '100%' }}
                value={draft.runner.seed ?? undefined}
                onChange={(value) =>
                  onMutate((next) => {
                    next.runner.seed = value ?? null
                  })
                }
              />
              <Button
                onClick={() =>
                  onMutate((next) => {
                    next.runner.seed = nextGeneratedSeed()
                  })
                }
              >
                生成
              </Button>
            </Flex>
          </Form.Item>
          <Form.Item label="Max Cases">
            <InputNumber
              min={1}
              style={{ width: '100%' }}
              value={draft.runner.diff_spike?.max_cases}
              onChange={(value) =>
                onMutate((next) => {
                  next.runner.diff_spike ||= defaultDiffRunnerConfig()
                  next.runner.diff_spike.max_cases =
                    value ?? next.runner.diff_spike.max_cases
                })
              }
            />
          </Form.Item>
          <Form.Item label="Max Reduction Rounds">
            <InputNumber
              min={1}
              style={{ width: '100%' }}
              value={draft.runner.diff_spike?.max_reduction_rounds}
              onChange={(value) =>
                onMutate((next) => {
                  next.runner.diff_spike ||= defaultDiffRunnerConfig()
                  next.runner.diff_spike.max_reduction_rounds =
                    value ?? next.runner.diff_spike.max_reduction_rounds
                })
              }
            />
          </Form.Item>
          <Form.Item label="History-Dependent Diff Min Test Instructions">
            <InputNumber
              min={1}
              style={{ width: '100%' }}
              value={draft.runner.diff_spike?.history_dependent_diff_min_test_instructions}
              onChange={(value) =>
                onMutate((next) => {
                  next.runner.diff_spike ||= defaultDiffRunnerConfig()
                  next.runner.diff_spike.history_dependent_diff_min_test_instructions =
                    value ?? next.runner.diff_spike.history_dependent_diff_min_test_instructions
                })
              }
            />
          </Form.Item>
        </div>
      ),
    })
  }

  return (
    <Form layout="vertical" className="editor-form">
      <Collapse
        className="editor-collapse"
        defaultActiveKey={collapseItems.map((item) => item.key).concat(['reporting', 'cores'])}
        items={[
          ...collapseItems,
          {
            key: 'reporting',
            label: 'Reporting',
            children: (
              <div className="editor-section-grid">
                <Form.Item label="Coverage 模式">
                  <Select
                    value={draft.reporting.coverage_collection}
                    options={coverageOptions}
                    onChange={(value: CoverageMode) =>
                      onMutate((next) => {
                        next.reporting.coverage_collection = value
                      })
                    }
                  />
                </Form.Item>
                <Form.Item label="结果与清理开关" className="field-span-2">
                  <div className="checkbox-grid">
                    <Checkbox
                      checked={draft.reporting.emit_execution_json}
                      onChange={(event) =>
                        onMutate((next) => {
                          next.reporting.emit_execution_json = event.target.checked
                        })
                      }
                    >
                      输出 execution JSON
                    </Checkbox>
                    <Checkbox
                      checked={draft.reporting.emit_execution_markdown}
                      onChange={(event) =>
                        onMutate((next) => {
                          next.reporting.emit_execution_markdown = event.target.checked
                        })
                      }
                    >
                      输出 execution Markdown
                    </Checkbox>
                    <Checkbox
                      checked={draft.reporting.delete_successful_pass_artifacts}
                      onChange={(event) =>
                        onMutate((next) => {
                          next.reporting.delete_successful_pass_artifacts = event.target.checked
                        })
                      }
                    >
                      删除成功 pass 产物
                    </Checkbox>
                    <Checkbox
                      checked={draft.reporting.delete_successful_run_artifacts}
                      onChange={(event) =>
                        onMutate((next) => {
                          next.reporting.delete_successful_run_artifacts = event.target.checked
                        })
                      }
                    >
                      删除成功 run 产物
                    </Checkbox>
                    <Checkbox
                      checked={draft.reporting.dedup.enabled}
                      onChange={(event) =>
                        onMutate((next) => {
                          next.reporting.dedup.enabled = event.target.checked
                        })
                      }
                    >
                      启用 diff 去重
                    </Checkbox>
                  </div>
                </Form.Item>
              </div>
            ),
          },
          {
            key: 'cores',
            label: 'Core 选择',
            children: (
              <div className="editor-section-grid">
                <Descriptions bordered size="small" column={2} className="field-span-2">
                  <Descriptions.Item label={runnerScope === 'diff-spike' ? '兼容目标核心' : '兼容核心'}>
                    {capabilityPlan.compatibleCoreIds.length}
                  </Descriptions.Item>
                  <Descriptions.Item label="当前可运行">
                    {capabilityPlan.canRun ? '是' : '否'}
                  </Descriptions.Item>
                </Descriptions>
                {capabilityPlan.spikeReason ? (
                  <Alert
                    className="field-span-2"
                    type="error"
                    showIcon
                    message="spike 与当前 workload 不兼容"
                    description={capabilityPlan.spikeReason}
                  />
                ) : null}
                {capabilityPlan.incompatibleSelected.length > 0 ? (
                  <Alert
                    className="field-span-2"
                    type={runnerScope === 'diff' ? 'error' : 'info'}
                    showIcon
                    message={
                      runnerScope === 'diff'
                        ? '当前选中的核心里有不兼容项'
                        : '当前选中的目标核心里有会被跳过的项'
                    }
                    description={
                      <div>
                        {capabilityPlan.incompatibleSelected.map((entry) => (
                          <div key={entry.coreId}>
                            {entry.coreId}：{entry.reason}
                          </div>
                        ))}
                      </div>
                    }
                  />
                ) : null}
                <Form.Item label={coreSelectionLabel ?? '目标 Core'} className="field-span-2">
                  {coreSelectionHelp}
                  <Select
                    mode="multiple"
                    allowClear
                    placeholder="留空表示自动挑选兼容核心"
                    value={draft.cores.selected}
                    options={coreOptions}
                    onChange={(value: string[]) =>
                      onMutate((next) => {
                        next.cores.selected = value
                      })
                    }
                  />
                </Form.Item>
                <Form.Item label="最大并发核心数">
                  <InputNumber
                    min={1}
                    style={{ width: '100%' }}
                    value={draft.cores.concurrency}
                    onChange={(value) =>
                      onMutate((next) => {
                        next.cores.concurrency = value ?? next.cores.concurrency
                      })
                    }
                  />
                </Form.Item>
                <Form.Item label="执行超时（秒）">
                  <InputNumber
                    min={1}
                    style={{ width: '100%' }}
                    value={draft.cores.execution_timeout_seconds}
                    onChange={(value) =>
                      onMutate((next) => {
                        next.cores.execution_timeout_seconds =
                          value ?? next.cores.execution_timeout_seconds
                      })
                    }
                  />
                </Form.Item>
                <Form.Item
                  label={runnerScope === 'diff' ? '共同实际扩展' : 'Spike 可配置扩展'}
                  className="field-span-2"
                >
                  {capabilityPlan.availableExtensions.length > 0 ? (
                    <Flex wrap gap={8}>
                      {capabilityPlan.availableExtensions.map((extension) => (
                        <Tag color="blue" key={extension}>
                          {extension}
                        </Tag>
                      ))}
                    </Flex>
                  ) : (
                    <Empty
                      image={Empty.PRESENTED_IMAGE_SIMPLE}
                      description={
                        runnerScope === 'diff'
                          ? '当前没有可用的共同扩展'
                          : 'Spike 在当前配置下没有可用扩展'
                      }
                    />
                  )}
                </Form.Item>
                {runnerScope === 'diff-spike' ? (
                  <Form.Item
                    label="各目标核心实际扩展（与 spike 取交集）"
                    className="field-span-2"
                  >
                    {capabilityPlan.perCoreExtensions.length > 0 ? (
                      <Flex vertical gap={12}>
                        {capabilityPlan.perCoreExtensions.map((entry) => (
                          <Card key={entry.coreId} size="small">
                            <Flex vertical gap={8}>
                              <Text strong>{entry.coreId}</Text>
                              <Flex wrap gap={8}>
                                {entry.extensions.map((extension) => (
                                  <Tag key={`${entry.coreId}-${extension}`}>{extension}</Tag>
                                ))}
                              </Flex>
                            </Flex>
                          </Card>
                        ))}
                      </Flex>
                    ) : (
                      <Empty
                        image={Empty.PRESENTED_IMAGE_SIMPLE}
                        description="当前没有可展示的目标核心扩展交集"
                      />
                    )}
                  </Form.Item>
                ) : null}
              </div>
            ),
          },
        ]}
      />
    </Form>
  )
}

function ReplayEditor(props: {
  draft: ReplayRunConfig
  onMutate: (mutator: (next: ReplayRunConfig) => void) => void
}) {
  const { draft, onMutate } = props

  return (
    <Form layout="vertical" className="editor-form">
      <Collapse
        className="editor-collapse"
        defaultActiveKey={['replay', 'reporting', 'runtime']}
        items={[
          {
            key: 'replay',
            label: 'Replay 输入',
            children: (
              <div className="editor-section-grid">
                <Form.Item label="Testcase JSON 路径" className="field-span-2">
                  <Input
                    value={draft.replay.testcase_path}
                    onChange={(event) =>
                      onMutate((next) => {
                        next.replay.testcase_path = event.target.value
                      })
                    }
                  />
                </Form.Item>
              </div>
            ),
          },
          {
            key: 'reporting',
            label: 'Reporting',
            children: (
              <div className="editor-section-grid">
                <Form.Item label="Coverage 模式">
                  <Select
                    value={draft.reporting.coverage_collection}
                    options={[
                      { label: 'off', value: 'off' },
                      { label: 'light', value: 'light' },
                      { label: 'full', value: 'full' },
                    ]}
                    onChange={(value: CoverageMode) =>
                      onMutate((next) => {
                        next.reporting.coverage_collection = value
                      })
                    }
                  />
                </Form.Item>
                <Form.Item label="结果与清理开关" className="field-span-2">
                  <div className="checkbox-grid">
                    <Checkbox
                      checked={draft.reporting.emit_execution_json}
                      onChange={(event) =>
                        onMutate((next) => {
                          next.reporting.emit_execution_json = event.target.checked
                        })
                      }
                    >
                      输出 execution JSON
                    </Checkbox>
                    <Checkbox
                      checked={draft.reporting.emit_execution_markdown}
                      onChange={(event) =>
                        onMutate((next) => {
                          next.reporting.emit_execution_markdown = event.target.checked
                        })
                      }
                    >
                      输出 execution Markdown
                    </Checkbox>
                    <Checkbox
                      checked={draft.reporting.delete_successful_pass_artifacts}
                      onChange={(event) =>
                        onMutate((next) => {
                          next.reporting.delete_successful_pass_artifacts = event.target.checked
                        })
                      }
                    >
                      删除成功 pass 产物
                    </Checkbox>
                    <Checkbox
                      checked={draft.reporting.delete_successful_run_artifacts}
                      onChange={(event) =>
                        onMutate((next) => {
                          next.reporting.delete_successful_run_artifacts = event.target.checked
                        })
                      }
                    >
                      删除成功 run 产物
                    </Checkbox>
                    <Checkbox
                      checked={draft.reporting.dedup.enabled}
                      onChange={(event) =>
                        onMutate((next) => {
                          next.reporting.dedup.enabled = event.target.checked
                        })
                      }
                    >
                      启用 diff 去重
                    </Checkbox>
                  </div>
                </Form.Item>
              </div>
            ),
          },
          {
            key: 'runtime',
            label: '运行环境',
            children: (
              <div className="editor-section-grid">
                <Form.Item label="执行超时（秒）">
                  <InputNumber
                    min={1}
                    style={{ width: '100%' }}
                    value={draft.runtime.execution_timeout_seconds}
                    onChange={(value) =>
                      onMutate((next) => {
                        next.runtime.execution_timeout_seconds =
                          value ?? next.runtime.execution_timeout_seconds
                      })
                    }
                  />
                </Form.Item>
              </div>
            ),
          },
        ]}
      />
    </Form>
  )
}

function AppShell() {
  const { message } = AntdApp.useApp()
  const [page, setPage] = useState<PageKey>('run')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [serviceBootstrap, setServiceBootstrap] = useState<ServiceBootstrapResponse | null>(null)
  const [serviceSettings, setServiceSettings] = useState<ServiceSettingsResponse | null>(null)
  const [configs, setConfigs] = useState<ConfigRecord[]>([])
  const [draftTemplates, setDraftTemplates] = useState<RunDraftCollection | null>(null)
  const [plugins, setPlugins] = useState<PluginsResponse | null>(null)
  const [jobs, setJobs] = useState<JobListEntry[]>([])
  const [jobDetailsById, setJobDetailsById] = useState<Record<string, JobRecord>>({})
  const [configSourceId, setConfigSourceId] = useState<string | null>(null)
  const [runSourceConfigId, setRunSourceConfigId] = useState<string | null>(null)
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null)
  const [jobResult, setJobResult] = useState<JobResultResponse | null>(null)
  const [jobInspectId, setJobInspectId] = useState<string | null>(null)
  const [resultDetailLoadingIds, setResultDetailLoadingIds] = useState<Set<string>>(new Set())
  const [configKind, setConfigKind] = useState<RunKind>('diff')
  const [configName, setConfigName] = useState('未命名配置')
  const [configDescription, setConfigDescription] = useState('')
  const [configDrafts, setConfigDrafts] = useState<RunDraftCollection | null>(null)
  const [runDrafts, setRunDrafts] = useState<RunDraftCollection | null>(null)
  const [runKind, setRunKind] = useState<RunKind>('diff')
  const [serviceModalOpen, setServiceModalOpen] = useState(false)
  const [authModalOpen, setAuthModalOpen] = useState(false)
  const [loginPassword, setLoginPassword] = useState(storedServicePassword())
  const [serviceBindIp, setServiceBindIp] = useState('0.0.0.0')
  const [serviceBindPort, setServiceBindPort] = useState<number | null>(8333)
  const [servicePasswordMode, setServicePasswordMode] = useState<PasswordUpdateMode>('keep')
  const [servicePasswordDraft, setServicePasswordDraft] = useState('')
  const [quickReplayCandidateId, setQuickReplayCandidateId] = useState<string | null>(null)
  const [loading, setLoading] = useState({
    bootstrap: true,
    run: false,
    save: false,
    result: false,
    jobDetail: false,
    inspect: false,
    service: false,
    auth: false,
  })
  const [error, setError] = useState<string | null>(null)
  const servicePasswordRequired = serviceBootstrap?.password_required === true

  function authRequired() {
    return servicePasswordRequired && !storedServicePassword()
  }

  function syncServiceForm(next: ServiceSettingsResponse) {
    setServiceBindIp(next.bind_ip)
    setServiceBindPort(next.bind_port)
    setServicePasswordMode('keep')
    setServicePasswordDraft('')
  }

  function resetConfigEditor() {
    if (!draftTemplates) return
    setConfigSourceId(null)
    setConfigDrafts((current) => {
      const base = current ? cloneRunDraftCollection(current) : cloneRunDraftCollection(draftTemplates)
      setRunDraftByKind(base, configKind, cloneExperiment(draftTemplates[configKind]))
      return base
    })
    setConfigName('未命名配置')
    setConfigDescription('')
  }

  function resetRunEditor() {
    if (!draftTemplates) return
    setRunSourceConfigId(null)
    setRunDrafts((current) => {
      const base = current ? cloneRunDraftCollection(current) : cloneRunDraftCollection(draftTemplates)
      setRunDraftByKind(base, runKind, cloneExperiment(draftTemplates[runKind]))
      return base
    })
  }

  function replaceConfigDraft(
    kind: RunKind,
    nextDraft: ExperimentConfig | ReplayRunConfig,
    nextName?: string,
    nextDescription?: string,
  ) {
    setConfigDrafts((current) => {
      const base = current
        ? cloneRunDraftCollection(current)
        : draftTemplates
          ? cloneRunDraftCollection(draftTemplates)
          : null
      if (!base) return current
      setRunDraftByKind(
        base,
        kind,
        kind === 'replay'
          ? normalizeReplayRunConfig(nextDraft as ReplayRunConfig, draftTemplates?.replay)
          : normalizeExperiment(
              nextDraft as ExperimentConfig,
              draftTemplates?.[kind] as ExperimentConfig | null,
            ),
      )
      return base
    })
    setConfigKind(kind)
    if (nextName !== undefined) setConfigName(nextName)
    if (nextDescription !== undefined) setConfigDescription(nextDescription)
  }

  function replaceRunDraft(kind: RunKind, nextDraft: ExperimentConfig | ReplayRunConfig) {
    setRunDrafts((current) => {
      const base = current
        ? cloneRunDraftCollection(current)
        : draftTemplates
          ? cloneRunDraftCollection(draftTemplates)
          : null
      if (!base) return current
      setRunDraftByKind(
        base,
        kind,
        kind === 'replay'
          ? normalizeReplayRunConfig(nextDraft as ReplayRunConfig, draftTemplates?.replay)
          : normalizeExperiment(
              nextDraft as ExperimentConfig,
              draftTemplates?.[kind] as ExperimentConfig | null,
            ),
      )
      return base
    })
  }

  function updateConfigExperimentDraft(mutator: (next: ExperimentConfig) => void) {
    setConfigDrafts((current) => {
      if (!current) return current
      if (configKind === 'replay') return current
      const next = cloneExperiment(current)
      const draft = normalizeExperiment(
        next[configKind] as ExperimentConfig,
        draftTemplates?.[configKind] as ExperimentConfig | null,
      )
      mutator(draft)
      next[configKind] = normalizeExperiment(
        draft,
        draftTemplates?.[configKind] as ExperimentConfig | null,
      )
      return next
    })
  }

  function updateConfigReplayDraft(mutator: (next: ReplayRunConfig) => void) {
    setConfigDrafts((current) => {
      if (!current) return current
      if (configKind !== 'replay') return current
      const next = cloneExperiment(current)
      const draft = normalizeReplayRunConfig(next.replay, draftTemplates?.replay)
      mutator(draft)
      next.replay = normalizeReplayRunConfig(draft, draftTemplates?.replay)
      return next
    })
  }

  function updateRunExperimentDraft(mutator: (next: ExperimentConfig) => void) {
    setRunDrafts((current) => {
      if (!current) return current
      if (runKind === 'replay') return current
      const next = cloneExperiment(current)
      const draft = normalizeExperiment(
        next[runKind] as ExperimentConfig,
        draftTemplates?.[runKind] as ExperimentConfig | null,
      )
      mutator(draft)
      next[runKind] = normalizeExperiment(
        draft,
        draftTemplates?.[runKind] as ExperimentConfig | null,
      )
      return next
    })
  }

  function updateRunReplayDraft(mutator: (next: ReplayRunConfig) => void) {
    setRunDrafts((current) => {
      if (!current) return current
      const next = cloneExperiment(current)
      const draft = normalizeReplayRunConfig(next.replay, draftTemplates?.replay)
      mutator(draft)
      next.replay = normalizeReplayRunConfig(draft, draftTemplates?.replay)
      return next
    })
  }

  function handleRequestError(fetchError: unknown, fallbackMessage?: string) {
    if (fetchError instanceof ApiRequestError && fetchError.status === 401) {
      persistServicePassword('')
      setLoginPassword('')
      setAuthModalOpen(true)
      setError('需要服务密码')
      return
    }
    setError(
      fetchError instanceof Error ? fetchError.message : fallbackMessage ?? String(fetchError),
    )
  }

  async function refreshHealth() {
    const data = await api<HealthResponse>('/api/health')
    setHealth(data)
  }

  async function refreshServiceBootstrap() {
    const data = await api<ServiceBootstrapResponse>('/api/service/bootstrap')
    setServiceBootstrap(data)
    if (!data.password_required) {
      setAuthModalOpen(false)
    }
    return data
  }

  async function refreshServiceSettings(resetForm = false) {
    const data = await api<ServiceSettingsResponse>('/api/service/settings')
    setServiceSettings(data)
    if (resetForm) {
      syncServiceForm(data)
    }
    return data
  }

  async function refreshConfigs() {
    const data = await api<ConfigListResponse>('/api/configs')
    const nextTemplates = createRunDraftCollection(data.draft_templates)
    setConfigs(data.configs)
    setDraftTemplates(nextTemplates)
    if (!configDrafts) {
      setConfigDrafts(cloneExperiment(nextTemplates))
      setConfigName('未命名配置')
      setConfigDescription('')
    }
    if (!runDrafts) {
      setRunDrafts(cloneExperiment(nextTemplates))
    }
  }

  async function refreshPlugins() {
    setPlugins(await api<PluginsResponse>('/api/plugins'))
  }

  async function refreshJobs() {
    const data = await api<JobListEntry[]>('/api/jobs/summary')
    setJobs(data)
    if (!selectedJobId && data.length > 0) {
      setSelectedJobId(data[0].id)
    }
  }

  async function loadJobDetail(jobId: string) {
    return api<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`)
  }

  async function refreshJobDetail(jobId: string) {
    const detail = await loadJobDetail(jobId)
    setJobDetailsById((current) => ({ ...current, [jobId]: detail }))
    return detail
  }

  async function loadJobResult(jobId: string) {
    return api<JobResultResponse>(`/api/jobs/${encodeURIComponent(jobId)}/result-summary`)
  }

  async function refreshResult(jobId: string) {
    setLoading((state) => ({ ...state, result: true }))
    try {
      const data = await loadJobResult(jobId)
      setJobResult((current) => mergeJobResultDetails(data, current))
    } finally {
      setLoading((state) => ({ ...state, result: false }))
    }
  }

  async function refreshResultSectionDetail(jobId: string, sectionId: string) {
    const loadingKey = `section:${sectionId}`
    setResultDetailLoadingIds((current) => new Set(current).add(loadingKey))
    try {
      const section = await api<ResultSection>(
        `/api/jobs/${encodeURIComponent(jobId)}/result-section?section_id=${encodeURIComponent(sectionId)}`,
      )
      setJobResult((current) => {
        if (!current || current.job_id !== jobId) return current
        return {
          ...current,
          sections: current.sections.map((entry) => (entry.id === section.id ? section : entry)),
        }
      })
    } finally {
      setResultDetailLoadingIds((current) => {
        const next = new Set(current)
        next.delete(loadingKey)
        return next
      })
    }
  }

  async function refreshExecutionReportDetail(jobId: string, reportId: string) {
    const loadingKey = `report:${reportId}`
    setResultDetailLoadingIds((current) => new Set(current).add(loadingKey))
    try {
      const report = await api<ExecutionReportSection>(
        `/api/jobs/${encodeURIComponent(jobId)}/execution-report?report_id=${encodeURIComponent(reportId)}`,
      )
      setJobResult((current) => {
        if (!current || current.job_id !== jobId) return current
        return {
          ...current,
          execution_reports: current.execution_reports.map((entry) =>
            entry.id === report.id ? report : entry,
          ),
        }
      })
    } finally {
      setResultDetailLoadingIds((current) => {
        const next = new Set(current)
        next.delete(loadingKey)
        return next
      })
    }
  }

  async function refreshInspectJob() {
    if (!jobInspectId) return
    setLoading((state) => ({ ...state, inspect: true }))
    try {
      await Promise.all([refreshJobs(), refreshJobDetail(jobInspectId)])
    } finally {
      setLoading((state) => ({ ...state, inspect: false }))
    }
  }

  useEffect(() => {
    let active = true
    ;(async () => {
      try {
        const [service] = await Promise.all([refreshServiceBootstrap(), refreshHealth()])
        if (service.password_required && !storedServicePassword()) {
          if (active) setAuthModalOpen(true)
          return
        }
        await Promise.all([
          refreshServiceSettings(true),
          refreshConfigs(),
          refreshPlugins(),
          refreshJobs(),
        ])
      } catch (fetchError) {
        if (active) handleRequestError(fetchError)
      } finally {
        if (active) {
          setLoading((state) => ({ ...state, bootstrap: false }))
        }
      }
    })()
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    const timer = window.setInterval(() => {
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') {
        return
      }
      const selectedStatus = jobs.find((job) => job.id === selectedJobId)?.status
      refreshHealth().catch(() => undefined)
      refreshServiceBootstrap().catch(() => undefined)
      if (authRequired()) return
      refreshJobs().catch(() => undefined)
      if (
        page === 'results' &&
        selectedJobId &&
        selectedStatus &&
        !isTerminalStatus(selectedStatus)
      ) {
        refreshResult(selectedJobId).catch(() => undefined)
      }
    }, Math.max(JOB_POLL_INTERVAL_MS, RESULT_POLL_INTERVAL_MS))
    return () => window.clearInterval(timer)
  }, [jobs, page, selectedJobId, servicePasswordRequired])

  useEffect(() => {
    if (!selectedJobId) {
      setJobResult(null)
      return
    }
    if (authRequired()) return
    if (page === 'results') {
      refreshResult(selectedJobId).catch((fetchError) => handleRequestError(fetchError))
      refreshJobDetail(selectedJobId).catch((fetchError) => handleRequestError(fetchError))
    }
  }, [page, selectedJobId, servicePasswordRequired])

  useEffect(() => {
    if (!jobInspectId || authRequired()) return
    refreshJobDetail(jobInspectId).catch((fetchError) => handleRequestError(fetchError))
  }, [jobInspectId, servicePasswordRequired])

  useEffect(() => {
    if (!configSourceId) return
    const selected = configs.find((config) => config.id === configSourceId)
    if (!selected || configDocumentKind(selected.config) !== configKind) {
      setConfigSourceId(null)
    }
  }, [configKind, configSourceId, configs])

  useEffect(() => {
    if (!runSourceConfigId) return
    const selected = configs.find((config) => config.id === runSourceConfigId)
    if (!selected || configDocumentKind(selected.config) !== runKind) {
      setRunSourceConfigId(null)
    }
  }, [runKind, runSourceConfigId, configs])

  async function openServiceSettings() {
    try {
      setLoading((state) => ({ ...state, service: true }))
      await refreshServiceSettings(true)
      setServiceModalOpen(true)
    } catch (fetchError) {
      handleRequestError(fetchError)
    } finally {
      setLoading((state) => ({ ...state, service: false }))
    }
  }

  async function saveServiceSettings() {
    const bindIp = serviceBindIp.trim()
    if (!bindIp) {
      message.error('请输入监听 IP')
      return
    }
    if (!serviceBindPort || serviceBindPort < 1 || serviceBindPort > 65535) {
      message.error('端口必须在 1 到 65535 之间')
      return
    }

    let passwordUpdate: { mode: PasswordUpdateMode; value?: string } = { mode: 'keep' }
    if (servicePasswordMode === 'clear') {
      passwordUpdate = { mode: 'clear' }
    } else if (servicePasswordMode === 'set') {
      const nextPassword = servicePasswordDraft.trim()
      if (!nextPassword) {
        message.error('新密码不能为空')
        return
      }
      passwordUpdate = { mode: 'set', value: nextPassword }
    }

    try {
      setLoading((state) => ({ ...state, service: true }))
      const saved = await api<ServiceSettingsResponse>('/api/service/settings', {
        method: 'PUT',
        body: JSON.stringify({
          bind_ip: bindIp,
          bind_port: serviceBindPort,
          password_update: passwordUpdate,
        }),
      })
      if (servicePasswordMode === 'set') {
        persistServicePassword(servicePasswordDraft.trim())
        setLoginPassword(servicePasswordDraft.trim())
      } else if (servicePasswordMode === 'clear') {
        persistServicePassword('')
        setLoginPassword('')
      }
      setServiceSettings(saved)
      syncServiceForm(saved)
      setServiceBootstrap(await refreshServiceBootstrap())
      setServiceModalOpen(false)
      message.success(
        saved.restart_required
          ? '服务配置已保存，IP/端口修改将在重启后生效'
          : '服务配置已保存',
      )
    } catch (fetchError) {
      handleRequestError(fetchError)
    } finally {
      setLoading((state) => ({ ...state, service: false }))
    }
  }

  async function unlockWithPassword() {
    const password = loginPassword.trim()
    if (!password) {
      message.error('请输入服务密码')
      return
    }
    persistServicePassword(password)
    try {
      setLoading((state) => ({ ...state, auth: true }))
      await Promise.all([
        refreshServiceSettings(true),
        refreshConfigs(),
        refreshPlugins(),
        refreshJobs(),
        selectedJobId ? refreshResult(selectedJobId) : Promise.resolve(),
        selectedJobId && page === 'results' ? refreshJobDetail(selectedJobId) : Promise.resolve(),
        jobInspectId ? refreshJobDetail(jobInspectId) : Promise.resolve(),
      ])
      setAuthModalOpen(false)
      setError(null)
      message.success('已解锁服务')
    } catch (fetchError) {
      persistServicePassword('')
      setLoginPassword('')
      if (fetchError instanceof ApiRequestError && fetchError.status === 401) {
        message.error('密码错误')
        return
      }
      handleRequestError(fetchError)
    } finally {
      setLoading((state) => ({ ...state, auth: false }))
    }
  }

  function loadConfigIntoEditor(config: ConfigRecord) {
    setConfigSourceId(config.id)
    replaceConfigDraft(
      configDocumentKind(config.config),
      documentToDraft(config.config),
      config.name,
      config.description ?? '',
    )
  }

  function fillRunFromConfig(config: ConfigRecord) {
    setRunSourceConfigId(config.id)
    const kind = configDocumentKind(config.config)
    setRunKind(kind)
    replaceRunDraft(kind, documentToDraft(config.config))
  }

  async function saveConfig(mode: 'create' | 'update') {
    if (!configDrafts) return
    try {
      setLoading((state) => ({ ...state, save: true }))
      const currentDraft = configDrafts[configKind]
      const payload = {
        name: configName.trim() || '未命名配置',
        description: cleanOptionalText(configDescription),
        config: draftToDocument(configKind, currentDraft),
      }
      const saved =
        mode === 'update' && configSourceId
          ? await api<ConfigRecord>(`/api/configs/${encodeURIComponent(configSourceId)}`, {
              method: 'PUT',
              body: JSON.stringify(payload),
            })
          : await api<ConfigRecord>('/api/configs', {
            method: 'POST',
            body: JSON.stringify(payload),
          })
      await refreshConfigs()
      setConfigSourceId(saved.id)
      replaceConfigDraft(
        configDocumentKind(saved.config),
        documentToDraft(saved.config),
        saved.name,
        saved.description ?? '',
      )
      message.success(mode === 'update' ? '配置已更新' : '配置已保存')
    } catch (saveError) {
      handleRequestError(saveError)
    } finally {
      setLoading((state) => ({ ...state, save: false }))
    }
  }

  async function deleteConfig(config: ConfigRecord) {
    try {
      await api(`/api/configs/${encodeURIComponent(config.id)}`, { method: 'DELETE' })
      if (configSourceId === config.id) {
        resetConfigEditor()
      }
      if (runSourceConfigId === config.id) {
        setRunSourceConfigId(null)
      }
      await refreshConfigs()
      message.success(`已删除 ${config.name}`)
    } catch (deleteError) {
      handleRequestError(deleteError)
    }
  }

  async function launchRun(kind: RunKind) {
    if (!runDrafts) return
    try {
      setLoading((state) => ({ ...state, run: true }))
      const currentDraft = runDrafts[kind]
      const job = await api<JobRecord>(runKindApiPath(kind), {
        method: 'POST',
        body: JSON.stringify({ config: draftToDocument(kind, currentDraft).config }),
      })
      setSelectedJobId(job.id)
      setPage('jobs')
      await refreshJobs()
      message.success(`已创建 ${runKindLabel(kind)} 任务 ${job.id}`)
    } catch (runError) {
      handleRequestError(runError)
    } finally {
      setLoading((state) => ({ ...state, run: false }))
    }
  }

  async function launchReplayFromResult(candidate: ReplayCandidate) {
    if (!selectedJobId) return
    try {
      setQuickReplayCandidateId(candidate.id)
      const job = await api<JobRecord>(`/api/jobs/${encodeURIComponent(selectedJobId)}/replay`, {
        method: 'POST',
        body: JSON.stringify({ candidate_id: candidate.id }),
      })
      setSelectedJobId(job.id)
      setPage('jobs')
      await refreshJobs()
      message.success(`已创建 Replay 任务 ${job.id}`)
    } catch (fetchError) {
      handleRequestError(fetchError)
    } finally {
      setQuickReplayCandidateId(null)
    }
  }

  function openJobInspect(jobId: string) {
    setJobInspectId(jobId)
  }

  const currentConfigDraft = configDrafts?.[configKind] ?? null
  const currentRunDraft = runDrafts?.[runKind] ?? null
  const configOptionsForKind = configs.filter(
    (config) => configDocumentKind(config.config) === configKind,
  )
  const runSourceOptions = configs.filter((config) => configDocumentKind(config.config) === runKind)
  const selectedConfigMeta = configs.find((config) => config.id === configSourceId) ?? null
  const selectedJob = jobs.find((job) => job.id === selectedJobId) ?? null
  const selectedJobDetail = selectedJobId ? jobDetailsById[selectedJobId] ?? null : null
  const inspectedJob = jobInspectId ? jobDetailsById[jobInspectId] ?? null : null
  const jobColumns: TableProps<JobListEntry>['columns'] = [
    {
      title: '任务',
      dataIndex: 'id',
      render: (_, job) => (
        <Space direction="vertical" size={0}>
          <Text strong>{job.id}</Text>
          <Text type="secondary">{jobKindLabel(job.kind)}</Text>
        </Space>
      ),
    },
    {
      title: '状态',
      dataIndex: 'status',
      render: (status: JobStatus) => <Badge status={statusColor(status)} text={status} />,
    },
    {
      title: '创建时间',
      dataIndex: 'created_at_ms',
      render: (value: number) => formatTime(value),
    },
    {
      title: '信息',
      dataIndex: 'message',
      render: (value: string | null) => value ?? '—',
    },
    {
      title: '事件',
      dataIndex: 'event_count',
      width: 110,
      render: (eventCount: number) => eventCount,
    },
    {
      title: '操作',
      key: 'actions',
      width: 220,
      render: (_, job) => (
        <Space wrap>
          <Button
            icon={<EyeOutlined />}
            onClick={() => openJobInspect(job.id)}
          >
            过程
          </Button>
          <Button
            type="link"
            onClick={() => {
              setSelectedJobId(job.id)
              setPage('results')
            }}
          >
            结果
          </Button>
        </Space>
      ),
    },
  ]

  if (loading.bootstrap) {
    return (
      <div className="app-loading">
        <Spin size="large" />
      </div>
    )
  }

  return (
    <Layout className="shell">
      <Sider width={248} className="shell-sider">
        <div className="brand-block">
          <Text className="brand-kicker">RISC-V Fuzz</Text>
          <Title level={3}>Workbench</Title>
        </div>
        <Menu
          mode="inline"
          selectedKeys={[page]}
          items={menuItems}
          onClick={(event) => setPage(event.key as PageKey)}
          className="shell-menu"
        />
      </Sider>
      <Layout>
        <Header className="shell-header">
          <Flex justify="space-between" align="center" gap={16}>
            <Space size={20}>
              <Statistic title="排队" value={health?.queued_jobs ?? 0} />
              <Statistic title="运行中" value={health?.running_jobs ?? 0} />
              <Statistic title="已完成" value={health?.completed_jobs ?? 0} />
            </Space>
            <Space>
              <Tag color="blue">v{health?.version ?? '—'}</Tag>
              {serviceBootstrap ? (
                <Tag color={serviceBootstrap.restart_required ? 'orange' : 'default'}>
                  {serviceBootstrap.bind_ip}:{serviceBootstrap.bind_port}
                </Tag>
              ) : null}
              <Button icon={<SettingOutlined />} loading={loading.service} onClick={openServiceSettings}>
                服务设置
              </Button>
              <Button
                icon={<ReloadOutlined />}
                onClick={() => {
                  refreshHealth().catch((fetchError) => handleRequestError(fetchError))
                  refreshServiceBootstrap().catch(() => undefined)
                  if (authRequired()) return
                  refreshJobs().catch(() => undefined)
                  refreshConfigs().catch(() => undefined)
                  refreshPlugins().catch(() => undefined)
                }}
              >
                刷新
              </Button>
            </Space>
          </Flex>
        </Header>
        <Content className="shell-content">
          {error ? (
            <Alert
              type="error"
              showIcon
              closable
              message="请求失败"
              description={error}
              onClose={() => setError(null)}
              style={{ marginBottom: 20 }}
            />
          ) : null}

          {authRequired() ? (
            <Alert
              type="warning"
              showIcon
              message="服务已启用密码保护"
              description="先输入服务密码，再加载插件、配置、任务和结果。"
              action={
                <Button size="small" icon={<LockOutlined />} onClick={() => setAuthModalOpen(true)}>
                  输入密码
                </Button>
              }
              style={{ marginBottom: 20 }}
            />
          ) : null}

          {page === 'plugins' ? (
            <Flex vertical gap={18}>
              {plugins?.load_error ? (
                <Alert type="error" showIcon message="插件加载失败" description={plugins.load_error} />
              ) : null}
              <div className="page-hero">
                <Title level={2}>Plugins</Title>
              </div>
              <div className="plugin-grid">
                {(plugins?.plugins ?? []).map((plugin) => {
                  const overall = pluginOverallTone(plugin)
                  const capabilityGroups = [
                    {
                      title: 'ISA',
                      items: plugin.capabilities.filter((item) =>
                        ['rv32', 'rv64'].includes(item.key),
                      ),
                    },
                    {
                      title: '访存',
                      items: plugin.capabilities.filter((item) =>
                        ['aligned', 'unaligned'].includes(item.key),
                      ),
                    },
                    {
                      title: 'Coverage',
                      items: plugin.capabilities.filter((item) =>
                        ['coverage_off', 'coverage_light', 'coverage_full'].includes(item.key),
                      ),
                    },
                  ]
                  return (
                    <Card
                      key={plugin.core_id}
                      className="plugin-card"
                      title={
                        <Flex justify="space-between" align="center">
                          <Space>
                            <ClusterOutlined />
                            <Text strong>{plugin.core_id}</Text>
                          </Space>
                          <Space>
                            <Tag color={overall.color}>{overall.label}</Tag>
                          </Space>
                        </Flex>
                      }
                    >
                      <Descriptions column={1} size="small" className="compact-descriptions">
                        <Descriptions.Item label="能力概览">
                          {plugin.capabilities.filter((item) => item.enabled).length} /{' '}
                          {plugin.capabilities.length} 已启用
                        </Descriptions.Item>
                        <Descriptions.Item label="程序内存">
                          {plugin.metadata.program_mem_range[0].toString(16)} -{' '}
                          {plugin.metadata.program_mem_range[1].toString(16)}
                        </Descriptions.Item>
                      </Descriptions>
                      <div className="plugin-capability-groups">
                        {capabilityGroups.map((group) => (
                          <div key={group.title} className="plugin-capability-group">
                            <Text type="secondary">{group.title}</Text>
                            <Flex wrap gap={10}>
                              {group.items.map((item) => {
                                const tone = pluginCapabilityTone(item.state)
                                return (
                                  <div key={item.key} className="plugin-capability-item">
                                    <Tag color={tone.color}>{item.label}</Tag>
                                    <Text>{tone.label}</Text>
                                    <Tooltip title={item.reason}>
                                      <QuestionCircleOutlined className="capability-help-icon" />
                                    </Tooltip>
                                  </div>
                                )
                              })}
                            </Flex>
                          </div>
                        ))}
                      </div>
                    </Card>
                  )
                })}
              </div>
            </Flex>
          ) : null}

          {page === 'configs' ? (
            <Card className="panel-card" title={`配置文件编辑 · ${runKindLabel(configKind)}`}>
              <Flex vertical gap={18}>
                <Flex wrap gap={12} align="flex-end" className="page-toolbar">
                  <Form.Item label="配置类型" className="toolbar-field">
                    <Select
                      value={configKind}
                      options={[
                        { label: 'Diff', value: 'diff' },
                        { label: 'Diff Spike', value: 'diff-spike' },
                        { label: 'Replay', value: 'replay' },
                      ]}
                      onChange={(value: RunKind) => {
                        setConfigKind(value)
                        setConfigSourceId(null)
                      }}
                    />
                  </Form.Item>
                  <Form.Item label="选择配置" className="toolbar-field toolbar-field-wide">
                    <Select
                      allowClear
                      placeholder="选择一个配置"
                      value={configSourceId ?? undefined}
                      options={configOptionsForKind.map((config) => ({
                        label: config.name,
                        value: config.id,
                      }))}
                      onChange={(value) => {
                        if (!value) {
                          resetConfigEditor()
                          return
                        }
                        const selected = configs.find((config) => config.id === value)
                        if (selected) {
                          loadConfigIntoEditor(selected)
                        }
                      }}
                    />
                  </Form.Item>
                  <Space wrap>
                    <Button onClick={resetConfigEditor}>新建配置</Button>
                    {selectedConfigMeta ? (
                      <Button
                        danger
                        icon={<DeleteOutlined />}
                        onClick={() => {
                          Modal.confirm({
                            title: `删除 ${selectedConfigMeta.name}`,
                            content: '这只会删除保存的配置，不会影响已经运行过的任务。',
                            okText: '删除',
                            okButtonProps: { danger: true },
                            onOk: () => deleteConfig(selectedConfigMeta),
                          })
                        }}
                      >
                        删除
                      </Button>
                    ) : null}
                  </Space>
                </Flex>

                <Form layout="vertical">
                  <Flex gap={16} wrap="wrap">
                    <Form.Item label="名称" className="field-wide">
                      <Input value={configName} onChange={(event) => setConfigName(event.target.value)} />
                    </Form.Item>
                    <Form.Item label="描述" className="field-wide">
                      <Input.TextArea
                        value={configDescription}
                        autoSize={{ minRows: 2, maxRows: 4 }}
                        onChange={(event) => setConfigDescription(event.target.value)}
                      />
                    </Form.Item>
                  </Flex>
                  {selectedConfigMeta ? (
                    <Descriptions column={2} size="small" className="compact-descriptions">
                      <Descriptions.Item label="创建时间">
                        {formatTime(selectedConfigMeta.created_at_ms)}
                      </Descriptions.Item>
                      <Descriptions.Item label="更新时间">
                        {formatTime(selectedConfigMeta.updated_at_ms)}
                      </Descriptions.Item>
                    </Descriptions>
                  ) : null}
                  <Space wrap style={{ marginTop: 16 }}>
                    <Button
                      icon={<SaveOutlined />}
                      loading={loading.save}
                      onClick={() => saveConfig('create')}
                    >
                      另存为新配置
                    </Button>
                    <Button
                      type="primary"
                      icon={<SaveOutlined />}
                      loading={loading.save}
                      disabled={!configSourceId}
                      onClick={() => saveConfig('update')}
                    >
                      覆盖当前配置
                    </Button>
                  </Space>
                </Form>

                <Divider style={{ marginBlock: 0 }} />

                {currentConfigDraft ? (
                  configKind === 'replay' ? (
                    <ReplayEditor
                      draft={currentConfigDraft as ReplayRunConfig}
                      onMutate={updateConfigReplayDraft}
                    />
                  ) : (
                    <ExperimentEditor
                      draft={currentConfigDraft as ExperimentConfig}
                      plugins={plugins?.plugins ?? []}
                      runnerScope={configKind}
                      coreSelectionLabel={
                        configKind === 'diff-spike' ? '对比目标 Core' : '目标 Core'
                      }
                      onMutate={updateConfigExperimentDraft}
                    />
                  )
                ) : (
                  <Empty description="没有可编辑配置" />
                )}
              </Flex>
            </Card>
          ) : null}

          {page === 'run' ? (
            <Card className="panel-card" title={`Run 参数 · ${runKindLabel(runKind)}`}>
              <Flex vertical gap={18}>
                <Flex wrap gap={12} align="flex-end" className="page-toolbar">
                  <Form.Item label="快速填充配置" className="toolbar-field toolbar-field-wide">
                    <Select
                      allowClear
                      placeholder={`选择一个 ${runKindLabel(runKind)} 配置`}
                      value={runSourceConfigId ?? undefined}
                      options={runSourceOptions.map((config) => ({
                        label: config.name,
                        value: config.id,
                      }))}
                      onChange={(value) => setRunSourceConfigId(value ?? null)}
                    />
                  </Form.Item>
                  <Space wrap>
                    <Button
                      onClick={() => {
                        const selected = configs.find((config) => config.id === runSourceConfigId)
                        if (selected) {
                          fillRunFromConfig(selected)
                        }
                      }}
                      disabled={!runSourceConfigId}
                    >
                      从配置填充
                    </Button>
                    <Button onClick={resetRunEditor}>恢复默认</Button>
                    <Button
                      type="primary"
                      icon={<PlayCircleOutlined />}
                      loading={loading.run}
                      onClick={() => launchRun(runKind)}
                    >
                      启动 {runKindLabel(runKind)}
                    </Button>
                  </Space>
                </Flex>

                {currentRunDraft ? (
                  <Tabs
                    activeKey={runKind}
                    onChange={(key) => setRunKind(key as RunKind)}
                    items={[
                      {
                        key: 'diff',
                        label: 'Diff',
                        children: (
                          <ExperimentEditor
                            draft={runDrafts?.diff ?? createFallbackExperiment()}
                            plugins={plugins?.plugins ?? []}
                            runnerScope="diff"
                            onMutate={updateRunExperimentDraft}
                          />
                        ),
                      },
                      {
                        key: 'diff-spike',
                        label: 'Diff Spike',
                        children: (
                          <ExperimentEditor
                            draft={runDrafts?.['diff-spike'] ?? createFallbackExperiment()}
                            plugins={plugins?.plugins ?? []}
                            runnerScope="diff-spike"
                            coreSelectionLabel="对比目标 Core"
                            onMutate={updateRunExperimentDraft}
                          />
                        ),
                      },
                      {
                        key: 'replay',
                        label: 'Replay',
                        children: (
                          <ReplayEditor
                            draft={runDrafts?.replay ?? createFallbackReplayRunConfig()}
                            onMutate={updateRunReplayDraft}
                          />
                        ),
                      },
                    ]}
                  />
                ) : (
                  <Empty description="没有可运行草稿" />
                )}
              </Flex>
            </Card>
          ) : null}

          {page === 'jobs' ? (
            <Card className="panel-card" title="任务列表">
              <Table rowKey="id" columns={jobColumns} dataSource={jobs} pagination={false} />
            </Card>
          ) : null}

          {page === 'results' ? (
            <Flex vertical gap={18}>
              <Card
                className="panel-card"
                title="结果选择"
                extra={
                  <Button
                    icon={<ReloadOutlined />}
                    loading={loading.result}
                    disabled={!selectedJobId}
                    onClick={() => {
                      if (!selectedJobId) return
                      refreshResult(selectedJobId).catch((fetchError) => handleRequestError(fetchError))
                    }}
                  >
                    刷新结果
                  </Button>
                }
              >
                <Flex justify="space-between" gap={16} wrap="wrap">
                  <Select
                    style={{ minWidth: 360 }}
                    placeholder="选择任务"
                    value={selectedJobId ?? undefined}
                    options={jobs.map((job) => ({
                      label: `${job.id} · ${jobKindLabel(job.kind)} · ${job.status}`,
                      value: job.id,
                    }))}
                    onChange={(value) => setSelectedJobId(value)}
                  />
                  {jobResult || selectedJob ? (
                    <Space wrap>
                      {selectedJob && isTerminalStatus(selectedJob.status) ? (
                        <Tag color="default">已停止自动刷新</Tag>
                      ) : selectedJob ? (
                        <Tag color="blue">运行中自动刷新</Tag>
                      ) : null}
                      {jobResult ? (
                        <>
                      <Tag color="blue">{jobKindLabel(jobResult.kind)}</Tag>
                      <Badge status={statusColor(jobResult.status)} text={jobResult.status} />
                        </>
                      ) : null}
                    </Space>
                  ) : null}
                </Flex>
              </Card>

              {jobResult?.message ? <Alert type="info" showIcon message={jobResult.message} /> : null}

              {selectedJobDetail ? (
                <Card className="panel-card" title="运行配置">
                  <JobConfigSummary job={selectedJobDetail} />
                </Card>
              ) : selectedJob ? (
                <Card className="panel-card" title="运行配置">
                  <Text type="secondary">正在加载任务配置…</Text>
                </Card>
              ) : null}

              {jobResult &&
              (jobResult.sections.length > 0 ||
                jobResult.execution_reports.length > 0 ||
                jobResult.replay_candidates.length > 0) ? (
                <Card className="panel-card" title="结果层次">
                  <ResultHierarchyView
                    result={jobResult}
                    emptyDescription="该任务目前没有层次化结果"
                    onReplay={launchReplayFromResult}
                    quickReplayCandidateId={quickReplayCandidateId}
                    onLoadSectionDetail={(sectionId) => {
                      if (!selectedJobId) return
                      refreshResultSectionDetail(selectedJobId, sectionId).catch((fetchError) =>
                        handleRequestError(fetchError),
                      )
                    }}
                    onLoadExecutionReportDetail={(reportId) => {
                      if (!selectedJobId) return
                      refreshExecutionReportDetail(selectedJobId, reportId).catch((fetchError) =>
                        handleRequestError(fetchError),
                      )
                    }}
                    detailLoadingIds={resultDetailLoadingIds}
                  />
                </Card>
              ) : null}

              {jobResult &&
              jobResult.sections.length === 0 &&
              jobResult.execution_reports.length === 0 &&
              jobResult.replay_candidates.length === 0 ? (
                <Card className="panel-card">
                  <Empty description="该任务目前没有可视化结果" />
                </Card>
              ) : null}
            </Flex>
          ) : null}
        </Content>
      </Layout>

      <Modal
        open={serviceModalOpen}
        title="服务设置"
        onCancel={() => setServiceModalOpen(false)}
        onOk={saveServiceSettings}
        okText="保存"
        confirmLoading={loading.service}
      >
        <Flex vertical gap={16}>
          <Paragraph type="secondary">
            这里修改的是后端服务配置文件。密码修改立即生效，IP 和端口修改需要重启服务后才会切换监听地址。
          </Paragraph>
          <Descriptions column={1} size="small" className="compact-descriptions">
            <Descriptions.Item label="当前监听">
              {serviceSettings?.active_bind_ip ?? serviceBootstrap?.active_bind_ip ?? '—'}:
              {serviceSettings?.active_bind_port ?? serviceBootstrap?.active_bind_port ?? '—'}
            </Descriptions.Item>
            <Descriptions.Item label="配置目标">
              {serviceSettings?.bind_ip ?? serviceBootstrap?.bind_ip ?? '—'}:
              {serviceSettings?.bind_port ?? serviceBootstrap?.bind_port ?? '—'}
            </Descriptions.Item>
          </Descriptions>
          {serviceSettings?.restart_required ? (
            <Alert type="warning" showIcon message="配置文件中的监听地址与当前进程不一致，重启后才会切换到新地址。" />
          ) : null}
          <Form layout="vertical">
            <Flex gap={16} wrap="wrap">
              <Form.Item label="监听 IP" className="field-compact">
                <Input value={serviceBindIp} onChange={(event) => setServiceBindIp(event.target.value)} />
              </Form.Item>
              <Form.Item label="监听端口" className="field-compact">
                <InputNumber
                  min={1}
                  max={65535}
                  style={{ width: '100%' }}
                  value={serviceBindPort ?? undefined}
                  onChange={(value) => setServiceBindPort(value ?? null)}
                />
              </Form.Item>
            </Flex>
            <Form.Item label="密码策略">
              <Select
                value={servicePasswordMode}
                options={[
                  { label: serviceSettings?.password_enabled ? '保持当前密码' : '保持无密码', value: 'keep' },
                  { label: '禁用密码', value: 'clear' },
                  { label: '设置新密码', value: 'set' },
                ]}
                onChange={(value: PasswordUpdateMode) => setServicePasswordMode(value)}
              />
            </Form.Item>
            {servicePasswordMode === 'set' ? (
              <Form.Item label="新密码">
                <Input.Password
                  value={servicePasswordDraft}
                  onChange={(event) => setServicePasswordDraft(event.target.value)}
                />
              </Form.Item>
            ) : null}
          </Form>
        </Flex>
      </Modal>

      <Modal
        open={authModalOpen}
        title="输入服务密码"
        closable={!serviceBootstrap?.password_required}
        maskClosable={!serviceBootstrap?.password_required}
        onCancel={() => setAuthModalOpen(false)}
        onOk={unlockWithPassword}
        okText="解锁"
        confirmLoading={loading.auth}
      >
        <Flex vertical gap={16}>
          <Paragraph type="secondary">
            服务配置文件已启用密码保护。输入当前密码后，前端会继续加载配置、任务和结果。
          </Paragraph>
          <Input.Password
            autoFocus
            value={loginPassword}
            onChange={(event) => setLoginPassword(event.target.value)}
            onPressEnter={() => {
              void unlockWithPassword()
            }}
          />
        </Flex>
      </Modal>

      <Modal
        open={jobInspectId !== null}
        title={jobInspectId ? `任务过程 · ${jobInspectId}` : '任务过程'}
        footer={null}
        width={1120}
        onCancel={() => setJobInspectId(null)}
      >
        {inspectedJob ? (
          <Flex vertical gap={16}>
            <Flex justify="space-between" align="center" wrap="wrap" gap={12}>
              <Descriptions size="small" column={2} className="compact-descriptions">
                <Descriptions.Item label="类型">
                  {jobKindLabel(inspectedJob.kind)}
                </Descriptions.Item>
                <Descriptions.Item label="状态">
                  <Badge status={statusColor(inspectedJob.status)} text={inspectedJob.status} />
                </Descriptions.Item>
                <Descriptions.Item label="创建时间">
                  {formatTime(inspectedJob.created_at_ms)}
                </Descriptions.Item>
                <Descriptions.Item label="结束时间">
                  {formatTime(inspectedJob.finished_at_ms)}
                </Descriptions.Item>
                <Descriptions.Item label="消息" span={2}>
                  {inspectedJob.message ?? '—'}
                </Descriptions.Item>
              </Descriptions>
              <Button
                type="link"
                onClick={() => {
                  setSelectedJobId(inspectedJob.id)
                  setPage('results')
                  setJobInspectId(null)
                }}
              >
                转到结果页
              </Button>
              <Button
                icon={<ReloadOutlined />}
                loading={loading.inspect}
                onClick={() => {
                  refreshInspectJob().catch((fetchError) => handleRequestError(fetchError))
                }}
              >
                刷新过程
              </Button>
            </Flex>

            <Card size="small" title="运行事件">
              <div className="event-log modal-event-log">
                {inspectedJob.events.length === 0 ? (
                  <Text type="secondary">暂无事件</Text>
                ) : (
                  inspectedJob.events.map((event, index) => (
                    <div key={`${event.timestamp_ms}-${index}`} className={`event-line event-${event.stream}`}>
                      <span>{new Date(event.timestamp_ms).toLocaleTimeString()}</span>
                      <span>{event.stream}</span>
                      <span>{event.line}</span>
                    </div>
                  ))
                )}
              </div>
            </Card>

            <Card size="small" title="运行配置">
              <JobConfigSummary job={inspectedJob} />
            </Card>
          </Flex>
        ) : jobInspectId ? (
          <Flex vertical gap={16}>
            <Spin />
          </Flex>
        ) : null}
      </Modal>
    </Layout>
  )
}

function SectionRenderer(props: {
  section: ResultSection
  contextNode?: ResultHierarchyNode
  onLoadDetail?: (sectionId: string) => void
  detailLoading?: boolean
  compact?: boolean
  autoLoadDetail?: boolean
}) {
  const { section, contextNode } = props
  const detailLoadAlert = (message: string, description: string, buttonLabel: string) => {
    if (props.autoLoadDetail) {
      return renderLazyDetailAlert({
        visible: section.summary_only && section.detail_available,
        loading: props.detailLoading,
        message: props.detailLoading ? '正在自动加载详情' : '小型详情会在展开后自动加载',
        description,
        buttonLabel: props.detailLoading ? '加载中' : '重新加载',
        onLoad: () => props.onLoadDetail?.(section.id),
      })
    }
    return renderLazyDetailAlert({
      visible: section.summary_only && section.detail_available,
      loading: props.detailLoading,
      message,
      description,
      buttonLabel,
      onLoad: () => props.onLoadDetail?.(section.id),
    })
  }
  if (section.report_type === 'execution_state') {
    const summaryRows = readCoreSummaryRows(section.data)
    const coreCount = executionStateCoreCount(section)
    const exceptionCount = executionStateExceptionCount(section)
    const insights = executionStateInsights(section, contextNode)
    const initializationStatus = String(section.data.initialization?.status ?? 'unknown').toUpperCase()
    const initializationDetail = String(section.data.initialization?.detail ?? '').trim()
    const showInitializationNote =
      !!section.data.initialization_failure ||
      (initializationDetail.length > 0 &&
        initializationStatus !== 'PASS' &&
        initializationStatus !== 'VERIFIED')
    return (
      <Flex vertical gap={16}>
        <Descriptions size="small" column={3}>
          <Descriptions.Item label="测试指令">
            {section.data.test_instruction_count ?? 0}
          </Descriptions.Item>
          <Descriptions.Item label="核心数">{coreCount}</Descriptions.Item>
          <Descriptions.Item label="异常总数">{exceptionCount}</Descriptions.Item>
          {insights.topLevelDifferenceTypes.length ? (
            <Descriptions.Item label="差异类型" span={3}>
              {insights.topLevelDifferenceTypes.join(' / ')}
            </Descriptions.Item>
          ) : null}
          {insights.localizationTypes.length ? (
            <Descriptions.Item label="定位阶段" span={3}>
              {insights.localizationTypes.join(' / ')}
            </Descriptions.Item>
          ) : null}
          {showInitializationNote ? (
            <Descriptions.Item label="初始化" span={3}>
              {initializationDetail || initializationStatus}
            </Descriptions.Item>
          ) : null}
        </Descriptions>
        <Table
          size="small"
          rowKey={(row: any) => readCoreId(row)}
          pagination={false}
          columns={[
            { title: '核心', render: (_, row: JsonValue) => readCoreId(row) },
            {
              title: '执行时长(s)',
              dataIndex: 'duration_seconds',
              render: (value: number | null) => (value !== null && value !== undefined ? value.toFixed(3) : '—'),
            },
            { title: '异常数', dataIndex: 'exception_count' },
            { title: '写指令数', dataIndex: 'instructions_with_writes' },
          ]}
          dataSource={summaryRows}
        />
        {section.data.initialization_failure ? (
          <Card size="small" title="初始化失败细节">
            <Descriptions size="small" column={2}>
              <Descriptions.Item label="指令索引">
                {section.data.initialization_failure.instruction_index}
              </Descriptions.Item>
              <Descriptions.Item label="分类">
                {section.data.initialization_failure.category ?? '—'}
              </Descriptions.Item>
              <Descriptions.Item label="指纹" span={2}>
                {section.data.initialization_failure.fingerprint ?? '—'}
              </Descriptions.Item>
              <Descriptions.Item label="原因" span={2}>
                {section.data.initialization_failure.reason ?? '—'}
              </Descriptions.Item>
            </Descriptions>
            {renderDedupBlock(section.data.initialization_failure.dedup)}
            <Table
              size="small"
              pagination={false}
              rowKey={(row: any) => `${readCoreId(row)}-${row.instruction}`}
              columns={[
                { title: '核心', render: (_, row: JsonValue) => readCoreId(row) },
                { title: '指令', dataIndex: 'instruction' },
                {
                  title: '寄存器写',
                  render: (_, row: JsonValue) => formatRegisterWrites(row.register_writes),
                },
                {
                  title: '内存写',
                  render: (_, row: JsonValue) => formatMemoryWrites(row.memory_writes),
                },
              ]}
              dataSource={section.data.initialization_failure.rows ?? []}
            />
          </Card>
        ) : null}
      </Flex>
    )
  }

  if (
    section.report_type === 'exception_removal' ||
    section.report_type === 'exception_trigger' ||
    section.report_type === 'exception_cause'
  ) {
    const differences = Array.isArray(section.data.differences) ? section.data.differences : []
    return (
      <Flex vertical gap={16}>
        {!props.compact ? (
          <Descriptions size="small" column={2}>
            {hasValue(section.data.original_test_instruction_count) ? (
              <Descriptions.Item label="原测试长度">
                {section.data.original_test_instruction_count}
              </Descriptions.Item>
            ) : null}
            {hasValue(section.data.final_test_instruction_count) ? (
              <Descriptions.Item label="当前测试长度">{section.data.final_test_instruction_count}</Descriptions.Item>
            ) : null}
            {hasValue(section.data.removed_count) ? (
              <Descriptions.Item label="移除数量">{section.data.removed_count}</Descriptions.Item>
            ) : null}
          </Descriptions>
        ) : null}
        {detailLoadAlert(
          '差异明细已按需加载',
          '结果页自动刷新时默认只传差异摘要，避免重复传输完整差异列表。',
          '加载完整差异列表',
        )}
        {differences.length > 0 ? (
          <Collapse
            items={differences.map((diff: JsonValue, index: number) => ({
              key: `${section.id}-${index}`,
              label: `${diff.instruction ?? 'difference'} · test#${diff.test_index ?? index}`,
              children: renderExceptionDifferenceDetails(diff, `${section.id}-${index}`),
            }))}
          />
        ) : null}
      </Flex>
    )
  }

  if (section.report_type === 'write_removal' || section.report_type === 'single_instruction_diff') {
    const differences = Array.isArray(section.data.differences) ? section.data.differences : []
    return (
      <Flex vertical gap={16}>
        {!props.compact ? (
          <Descriptions size="small" column={2}>
            {hasValue(section.data.original_test_instruction_count) ? (
              <Descriptions.Item label="原测试长度">
                {section.data.original_test_instruction_count}
              </Descriptions.Item>
            ) : null}
            {hasValue(section.data.final_test_instruction_count) ? (
              <Descriptions.Item label="当前测试长度">{section.data.final_test_instruction_count}</Descriptions.Item>
            ) : null}
            {hasValue(section.data.removed_count) ? (
              <Descriptions.Item label="移除数量">{section.data.removed_count}</Descriptions.Item>
            ) : null}
            {hasValue(section.data.extra_history_removed_count) ? (
              <Descriptions.Item label="历史额外移除">
                {section.data.extra_history_removed_count}
              </Descriptions.Item>
            ) : null}
          </Descriptions>
        ) : null}
        {detailLoadAlert(
          '写差异明细已按需加载',
          '结果页自动刷新时默认只传写差异摘要，避免重复传输完整差异列表。',
          '加载完整写差异',
        )}
        {differences.length > 0 ? (
          props.compact && section.report_type === 'single_instruction_diff' ? (
            <Flex vertical gap={8}>
              {differences.map((diff: JsonValue, index: number) => (
                <Card
                  key={`${section.id}-${index}`}
                  size="small"
                  title={`${diff.instruction ?? 'difference'} · ${diff.classification ?? 'write diff'}`}
                >
                  {renderWriteDifferenceBrief(diff)}
                </Card>
              ))}
            </Flex>
          ) : (
            <Collapse
              items={differences.map((diff: JsonValue, index: number) => ({
                key: `${section.id}-${index}`,
                label: `${diff.instruction ?? 'difference'} · ${diff.classification ?? 'write diff'}`,
                children: renderWriteDifferenceDetails(diff, `${section.id}-${index}`),
              }))}
            />
          )
        ) : null}
      </Flex>
    )
  }

  if (section.report_type === 'history_dependent_diff') {
    const fields = reportFields(section)
    const difference = fields.difference
    return (
      <Flex vertical gap={16}>
        <Descriptions size="small" column={2}>
          <Descriptions.Item label="原始全局索引">
            {fields.original_global_index ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="原始测试索引">
            {fields.original_target_index ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="历史起点">{fields.minimized_start ?? '—'}</Descriptions.Item>
          <Descriptions.Item label="依赖历史指令数">
            {fields.history_instruction_count ?? '—'}
          </Descriptions.Item>
        </Descriptions>
        {difference ? (
          <Card size="small" title="定位后保留的差异">
            {props.compact
              ? renderWriteDifferenceBrief(difference)
              : renderWriteDifferenceDetails(difference, `${section.id}-history`)}
          </Card>
        ) : (
          <Alert
            type="warning"
            showIcon
            message="定位后未在最小化用例中重新捕获写差异"
            description="当前报告只保留了历史窗口范围；如果需要进一步核对，可以直接查看同目录下的 replay 产物。"
          />
        )}
      </Flex>
    )
  }

  if (section.report_type === 'single_instruction_diff_failure') {
    const fields = reportFields(section)
    return (
      <Flex vertical gap={16}>
        <Alert
          type="warning"
          showIcon
          message="单指令差异定位失败"
          description={fields.failure_reason ?? '—'}
        />
        <Descriptions size="small" column={2}>
          <Descriptions.Item label="目标测试索引">
            {fields.target_test_instruction_index ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="实际首个差异测试索引">
            {fields.actual_first_difference_test_index ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="目标全局索引">
            {fields.target_global_index ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="实际首个差异全局索引">
            {fields.actual_global_index ?? '—'}
          </Descriptions.Item>
        </Descriptions>
      </Flex>
    )
  }

  if (section.report_type === 'history_dependent_diff_failure') {
    const fields = reportFields(section)
    return (
      <Flex vertical gap={16}>
        <Alert
          type="warning"
          showIcon
          message="历史依赖差异定位失败"
          description={fields.failure_reason ?? '—'}
        />
        <Descriptions size="small" column={2}>
          <Descriptions.Item label="测试索引">{fields.test_index ?? '—'}</Descriptions.Item>
          <Descriptions.Item label="全局索引">{fields.global_index ?? '—'}</Descriptions.Item>
        </Descriptions>
        <Table
          size="small"
          pagination={false}
          rowKey={(row: any) => `${section.id}-${readCoreId(row)}`}
          columns={[
            { title: '核心', render: (_, row: JsonValue) => readCoreId(row) },
            {
              title: '寄存器写',
              render: (_, row: JsonValue) => formatRegisterWrites(row.register_writes),
            },
            {
              title: '内存写',
              render: (_, row: JsonValue) => formatMemoryWrites(row.memory_writes),
            },
          ]}
          dataSource={fields.rows ?? []}
        />
      </Flex>
    )
  }

  if (section.report_type === 'history_candidate') {
    const fields = reportFields(section)
    const difference = fields.difference
    return (
      <Flex vertical gap={16}>
        <Descriptions size="small" column={2}>
          <Descriptions.Item label="原始历史起点">{fields.original_start ?? '—'}</Descriptions.Item>
          <Descriptions.Item label="原始目标测试索引">
            {fields.original_target_index ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="候选目标测试索引">
            {fields.candidate_target_index ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="候选全局索引">
            {fields.display_global_index ?? '—'}
          </Descriptions.Item>
          {fields.cause_detail ? (
            <Descriptions.Item label="说明" span={2}>
              {fields.cause_detail}
            </Descriptions.Item>
          ) : null}
        </Descriptions>
        {difference ? (
          <Card size="small" title="候选差异">
            {props.compact
              ? renderWriteDifferenceBrief(difference)
              : renderWriteDifferenceDetails(difference, `${section.id}-candidate`)}
          </Card>
        ) : (
          <Alert
            type="info"
            showIcon
            message="该候选窗口中未复现历史依赖差异"
          />
        )}
      </Flex>
    )
  }

  if (section.report_type === 'observation_probe') {
    const outcome = section.data.outcome ?? {}
    const observations = Array.isArray(section.data.observations) ? section.data.observations : []
    const registerProbeCount = sectionRegisterProbeCount(section)
    const memoryProbeCount = sectionMemoryProbeCount(section)
    const outcomeType =
      outcome.kind === 'refuted'
        ? 'success'
        : outcome.kind === 'confirmed' || outcome.kind === 'mismatch_disappeared'
          ? 'warning'
          : 'info'
    return (
      <Flex vertical gap={16}>
        <Alert
          type={outcomeType}
          showIcon
          message={outcome.summary ?? observationProbeOutcomeLabel(section.data)}
          description={outcome.reason ?? undefined}
        />
        <Descriptions size="small" column={2}>
          <Descriptions.Item label="目标测试索引">
            {section.data.target_test_instruction_index ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="目标指令">
            {section.data.target_instruction ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="目标差异仍存在">
            {formatBooleanText(section.data.target_mismatch_persists)}
          </Descriptions.Item>
          <Descriptions.Item label="观测结论">{outcome.kind ?? '—'}</Descriptions.Item>
          <Descriptions.Item label="寄存器探针">
            {registerProbeCount}
          </Descriptions.Item>
          <Descriptions.Item label="内存探针">
            {memoryProbeCount}
          </Descriptions.Item>
          <Descriptions.Item label="探针寄存器">
            {section.data.probe_register ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="探针地址寄存器">
            {section.data.probe_address_register ?? '—'}
          </Descriptions.Item>
        </Descriptions>
        {detailLoadAlert(
          '差异性质判定明细已按需加载',
          '结果页自动刷新时默认只传判定摘要，避免重复传输完整探针观测表。',
          '加载完整判定详情',
        )}
        {(section.data.register_probes?.length ?? 0) > 0 ? (
          <Card size="small" title="寄存器探针列表">
            <Space wrap>
              {section.data.register_probes.map((registerName: string) => (
                <Tag key={`${section.id}-${registerName}`}>{registerName}</Tag>
              ))}
            </Space>
          </Card>
        ) : null}
        {(section.data.memory_probes?.length ?? 0) > 0 ? (
          <Card size="small" title="内存探针列表">
            <Space wrap>
              {section.data.memory_probes.map((offset: number) => (
                <Tag key={`${section.id}-${offset}`}>{formatHex(offset)}</Tag>
              ))}
            </Space>
          </Card>
        ) : null}
        {observations.length > 0 ? (
          <Table
            size="small"
            pagination={{ pageSize: 10 }}
            rowKey={(row: any) => `${section.id}-${row.test_index}-${row.global_index}`}
            columns={[
              { title: '测试索引', dataIndex: 'test_index', width: 90 },
              { title: '全局索引', dataIndex: 'global_index', width: 90 },
              { title: '指令', dataIndex: 'asm', width: 260 },
              {
                title: '探针',
                width: 180,
                render: (_, row: JsonValue) => {
                  if (row.probe?.kind === 'copy_reg') {
                    return `copy ${row.probe.source_register ?? '—'}`
                  }
                  if (row.probe?.kind === 'load_byte') {
                    return `load byte @ +${formatHex(row.probe.memory_offset)}`
                  }
                  return row.probe?.kind ?? '—'
                },
              },
              {
                title: '各核心观测值',
                width: 280,
                render: (_, row: JsonValue) => formatProbeValues(row.per_implementation ?? {}),
              },
              {
                title: '完整',
                width: 80,
                render: (_, row: JsonValue) => formatBooleanText(row.is_complete, '是', '否'),
              },
              {
                title: '差异',
                width: 80,
                render: (_, row: JsonValue) => formatBooleanText(row.is_mismatch, '是', '否'),
              },
            ]}
            dataSource={observations}
          />
        ) : null}
      </Flex>
    )
  }

  if (section.report_type === 'testcase') {
    const rows = Array.isArray(section.data.rows) ? section.data.rows : []
    return (
      <Flex vertical gap={16}>
        <Descriptions size="small" column={3}>
          <Descriptions.Item label="ISA">{section.data.isa_base ?? '—'}</Descriptions.Item>
          <Descriptions.Item label="Hart 数">{section.data.hart_count ?? '—'}</Descriptions.Item>
          <Descriptions.Item label="Seed">{section.data.seed ?? '—'}</Descriptions.Item>
          <Descriptions.Item label="Init 指令">
            {section.data.init_instruction_count ?? '—'}
          </Descriptions.Item>
          <Descriptions.Item label="Test 指令">
            {section.data.test_instruction_count ?? rows.length}
          </Descriptions.Item>
          <Descriptions.Item label="非对齐">
            {formatBooleanText(section.data.unaligned_access_required)}
          </Descriptions.Item>
          <Descriptions.Item label="核心" span={3}>
            <Space wrap>
              {(section.data.core_ids ?? []).map((coreId: string) => (
                <Tag key={`${section.id}-${coreId}`}>{coreId}</Tag>
              ))}
            </Space>
          </Descriptions.Item>
        </Descriptions>
        {detailLoadAlert(
          '测试用例明细已按需加载',
          '展开结果树时默认只传摘要，避免把整份 testcase 行表重复推给前端。',
          '加载完整指令表',
        )}
        {rows.length > 0 ? (
          <Table
            size="small"
            pagination={{ pageSize: 50, showSizeChanger: true }}
            rowKey={(row: JsonValue) => `${section.id}-${row.phase}-${row.test_index}`}
            columns={[
              { title: '阶段', dataIndex: 'phase', width: 90 },
              { title: '测试索引', dataIndex: 'test_index', width: 100 },
              {
                title: 'Hart',
                dataIndex: 'hart_id',
                width: 90,
                render: (value: number | null) => value ?? '—',
              },
              { title: '指令', dataIndex: 'instruction' },
            ]}
            dataSource={rows}
          />
        ) : null}
      </Flex>
    )
  }

  if (section.data.fields && typeof section.data.fields === 'object') {
    return (
      <Descriptions size="small" column={1}>
        {Object.entries(section.data.fields).map(([key, value]) => (
          <Descriptions.Item key={key} label={key}>
            <StructuredValueRenderer value={value} />
          </Descriptions.Item>
        ))}
      </Descriptions>
    )
  }

  return <StructuredValueRenderer value={section.data} />
}

function ExecutionReportRenderer(props: {
  report: ExecutionReportSection
  onLoadDetail?: (reportId: string) => void
  detailLoading?: boolean
}) {
  const { report } = props
  const summary = report.data.summary ?? {}
  const stats = executionReportStats(report)
  const rows = report.data.rows ?? []
  return (
    <Flex vertical gap={18}>
      <Flex gap={16} wrap="wrap">
        <Statistic title="总行数" value={stats.totalRows} />
        <Statistic title="Traceable" value={stats.traceableRows} />
        <Statistic title="Framework" value={stats.frameworkRows} />
        <Statistic title="Traceable 写行数" value={stats.traceableWriteRows} />
        <Statistic title="Framework 写行数" value={stats.frameworkWriteRows} />
        <Statistic title="Traceable 异常行数" value={stats.traceableExceptionRows} />
        <Statistic title="Framework 异常行数" value={stats.frameworkExceptionRows} />
        {summary.timed_rows !== undefined ? (
          <Statistic title="带时序信息" value={summary.timed_rows ?? 0} />
        ) : null}
      </Flex>
      {report.summary_only && report.detail_available ? (
        <Alert
          type="info"
          showIcon
          message="执行明细已按需加载"
          description={
            <Space wrap>
              <Text type="secondary">列表页默认只传统计摘要，避免在自动刷新时反复传输完整 trace 行表。</Text>
              <Button
                size="small"
                loading={props.detailLoading}
                onClick={() => props.onLoadDetail?.(report.id)}
              >
                加载完整 Trace
              </Button>
            </Space>
          }
        />
      ) : null}
      {rows.length > 0 ? (
        <Table
          size="small"
          rowKey={(row: any) => `${report.id}-${row.hart_id}-${row.raw_index}`}
          scroll={{ x: 1200 }}
          pagination={{ pageSize: 12 }}
          columns={[
            { title: 'Hart', dataIndex: 'hart_id', width: 70 },
            { title: 'Raw', dataIndex: 'raw_index', width: 80 },
            { title: 'Kind', dataIndex: 'kind', width: 100 },
            { title: 'Slot', dataIndex: 'trace_slot_label', width: 110 },
            { title: 'PC', dataIndex: 'pc', width: 120, render: formatHex },
            { title: 'ASM', dataIndex: 'asm', width: 260 },
            {
              title: 'Reg Writes',
              width: 220,
              render: (_, row: JsonValue) => formatRegisterWrites(row.register_writes),
            },
            {
              title: 'Mem Writes',
              width: 220,
              render: (_, row: JsonValue) => formatMemoryWrites(row.memory_writes),
            },
            {
              title: 'Exceptions',
              width: 180,
              render: (_, row: JsonValue) => formatExceptions(row.exceptions),
            },
          ]}
          dataSource={rows}
        />
      ) : null}
    </Flex>
  )
}

export default function App() {
  return (
    <AntdApp>
      <AppShell />
    </AntdApp>
  )
}
