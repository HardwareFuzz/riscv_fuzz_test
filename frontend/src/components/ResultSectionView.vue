<script setup lang="ts">
import StructuredValueView from './StructuredValueView.vue'
import {
  formatExceptions,
  formatMemoryWrites,
  formatRegisterWrites,
  readCoreId,
  readCoreList,
  readCoreSummaryRows,
  simpleFieldEntries,
  type ResultSection,
} from '../model'

const props = defineProps<{
  section: ResultSection
}>()
</script>

<template>
  <div v-if="props.section.report_type === 'execution_state'" class="details-content">
    <div class="summary-list">
      <div class="summary-item">
        <span>测试指令</span>
        <strong>{{ props.section.data.test_instruction_count ?? 0 }}</strong>
      </div>
      <div class="summary-item">
        <span>核心数</span>
        <strong>{{ readCoreSummaryRows(props.section.data).length || readCoreList(props.section.data).length }}</strong>
      </div>
      <div class="summary-item">
        <span>初始化状态</span>
        <strong>{{ String(props.section.data.initialization?.status ?? 'unknown').toUpperCase() }}</strong>
      </div>
      <div class="summary-item wide-summary-item">
        <span>初始化详情</span>
        <strong>{{ props.section.data.initialization?.detail ?? '无初始化信息' }}</strong>
      </div>
      <div v-if="readCoreList(props.section.data).length" class="summary-item wide-summary-item">
        <span>核心列表</span>
        <div class="chip-row">
          <span
            v-for="coreId in readCoreList(props.section.data)"
            :key="`${props.section.id}-${coreId}`"
            class="chip muted"
          >
            {{ coreId }}
          </span>
        </div>
      </div>
    </div>

    <div class="table-scroll">
      <table class="doctor-table">
        <thead>
          <tr>
            <th>核心</th>
            <th>执行时长(s)</th>
            <th>异常数</th>
            <th>写指令数</th>
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="row in readCoreSummaryRows(props.section.data)"
            :key="`${props.section.id}-${readCoreId(row)}`"
          >
            <td>{{ readCoreId(row) }}</td>
            <td>{{ row.duration_seconds?.toFixed?.(3) ?? '—' }}</td>
            <td>{{ row.exception_count }}</td>
            <td>{{ row.instructions_with_writes }}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-if="props.section.data.initialization_failure" class="details-stack">
      <div class="summary-list">
        <div class="summary-item">
          <span>指令索引</span>
          <strong>{{ props.section.data.initialization_failure.instruction_index }}</strong>
        </div>
        <div class="summary-item">
          <span>分类</span>
          <strong>{{ props.section.data.initialization_failure.category ?? '—' }}</strong>
        </div>
        <div class="summary-item wide-summary-item">
          <span>原因</span>
          <strong>{{ props.section.data.initialization_failure.reason ?? '—' }}</strong>
        </div>
      </div>
      <div class="table-scroll">
        <table class="doctor-table">
          <thead>
            <tr>
              <th>核心</th>
              <th>指令</th>
              <th>寄存器写</th>
              <th>内存写</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="row in props.section.data.initialization_failure.rows ?? []"
              :key="`${props.section.id}-${readCoreId(row)}-${row.instruction}`"
            >
              <td>{{ readCoreId(row) }}</td>
              <td>{{ row.instruction }}</td>
              <td>{{ formatRegisterWrites(row.register_writes) }}</td>
              <td>{{ formatMemoryWrites(row.memory_writes) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <div
    v-else-if="props.section.report_type === 'exception_removal' || props.section.report_type === 'exception_cause'"
    class="details-content"
  >
    <div class="summary-list">
      <div v-if="props.section.data.original_test_instruction_count !== undefined" class="summary-item">
        <span>原测试长度</span>
        <strong>{{ props.section.data.original_test_instruction_count }}</strong>
      </div>
      <div v-if="props.section.data.final_test_instruction_count !== undefined" class="summary-item">
        <span>当前测试长度</span>
        <strong>{{ props.section.data.final_test_instruction_count }}</strong>
      </div>
      <div v-if="props.section.data.removed_count !== undefined" class="summary-item">
        <span>移除数量</span>
        <strong>{{ props.section.data.removed_count }}</strong>
      </div>
    </div>

    <details
      v-for="(diff, index) in props.section.data.differences ?? []"
      :key="`${props.section.id}-${index}`"
      class="details-block nested-details"
    >
      <summary>
        <strong>{{ diff.instruction ?? 'difference' }}</strong>
        <span class="stage-tag">test#{{ diff.test_index ?? index }}</span>
      </summary>
      <div class="details-content">
        <div class="summary-list">
          <div class="summary-item">
            <span>测试索引</span>
            <strong>{{ diff.test_index ?? '—' }}</strong>
          </div>
          <div class="summary-item">
            <span>全局索引</span>
            <strong>{{ diff.global_index ?? '—' }}</strong>
          </div>
        </div>
        <div class="table-scroll">
          <table class="doctor-table">
            <thead>
              <tr>
                <th>核心</th>
                <th>指令</th>
                <th>寄存器上下文</th>
                <th>内存上下文</th>
                <th>异常</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in diff.rows ?? []" :key="`${diff.global_index}-${readCoreId(row)}`">
                <td>{{ readCoreId(row) }}</td>
                <td>{{ row.instruction }}</td>
                <td>{{ row.register_context }}</td>
                <td>{{ row.memory_context }}</td>
                <td>{{ formatExceptions(row.exceptions) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </details>
  </div>

  <div
    v-else-if="
      props.section.report_type === 'write_removal' ||
      props.section.report_type === 'single_instruction_diff' ||
      props.section.report_type === 'history_dependent_diff'
    "
    class="details-content"
  >
    <div class="summary-list">
      <div v-if="props.section.data.original_test_instruction_count !== undefined" class="summary-item">
        <span>原测试长度</span>
        <strong>{{ props.section.data.original_test_instruction_count }}</strong>
      </div>
      <div v-if="props.section.data.final_test_instruction_count !== undefined" class="summary-item">
        <span>当前测试长度</span>
        <strong>{{ props.section.data.final_test_instruction_count }}</strong>
      </div>
      <div v-if="props.section.data.removed_count !== undefined" class="summary-item">
        <span>移除数量</span>
        <strong>{{ props.section.data.removed_count }}</strong>
      </div>
      <div v-if="props.section.data.extra_history_removed_count !== undefined" class="summary-item">
        <span>历史额外移除</span>
        <strong>{{ props.section.data.extra_history_removed_count }}</strong>
      </div>
    </div>

    <details
      v-for="(diff, index) in props.section.data.differences ?? []"
      :key="`${props.section.id}-${index}`"
      class="details-block nested-details"
    >
      <summary>
        <strong>{{ diff.instruction ?? 'difference' }}</strong>
        <span class="stage-tag">{{ diff.classification ?? 'write diff' }}</span>
      </summary>
      <div class="details-content">
        <div class="summary-list">
          <div class="summary-item">
            <span>测试索引</span>
            <strong>{{ diff.test_index ?? '—' }}</strong>
          </div>
          <div class="summary-item">
            <span>全局索引</span>
            <strong>{{ diff.global_index ?? '—' }}</strong>
          </div>
          <div class="summary-item">
            <span>分类</span>
            <strong>{{ diff.classification ?? '—' }}</strong>
          </div>
          <div class="summary-item wide-summary-item">
            <span>原因</span>
            <strong>{{ diff.cause_detail ?? '—' }}</strong>
          </div>
        </div>
        <div class="table-scroll">
          <table class="doctor-table">
            <thead>
              <tr>
                <th>核心</th>
                <th>指令</th>
                <th>寄存器上下文</th>
                <th>内存上下文</th>
                <th>寄存器写</th>
                <th>内存写</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in diff.rows ?? []" :key="`${diff.global_index}-${readCoreId(row)}`">
                <td>{{ readCoreId(row) }}</td>
                <td>{{ row.instruction }}</td>
                <td>{{ row.register_context }}</td>
                <td>{{ row.memory_context }}</td>
                <td>{{ formatRegisterWrites(row.register_writes) }}</td>
                <td>{{ formatMemoryWrites(row.memory_writes) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </details>
  </div>

  <div v-else-if="simpleFieldEntries(props.section.data.fields).length" class="structured-block">
    <div
      v-for="[key, value] in simpleFieldEntries(props.section.data.fields)"
      :key="`${props.section.id}-${key}`"
      class="structured-row"
    >
      <div class="structured-key">{{ key }}</div>
      <div class="structured-value">
        <StructuredValueView :value="value" />
      </div>
    </div>
  </div>

  <StructuredValueView v-else :value="props.section.data" />
</template>
