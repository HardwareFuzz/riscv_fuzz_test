<script setup lang="ts">
import { computed } from 'vue'
import {
  executionReportStats,
  formatExceptions,
  formatHex,
  formatMemoryWrites,
  formatRegisterWrites,
  type ExecutionReportSection,
} from '../model'

const props = defineProps<{
  report: ExecutionReportSection
}>()

const stats = computed(() => executionReportStats(props.report))
</script>

<template>
  <div class="details-stack">
    <div class="stat-grid slim">
      <div class="stat-box">
        <span>总行数</span>
        <strong>{{ stats.totalRows }}</strong>
      </div>
      <div class="stat-box">
        <span>Traceable</span>
        <strong>{{ stats.traceableRows }}</strong>
      </div>
      <div class="stat-box">
        <span>Framework</span>
        <strong>{{ stats.frameworkRows }}</strong>
      </div>
      <div class="stat-box">
        <span>Traceable 写行数</span>
        <strong>{{ stats.traceableWriteRows }}</strong>
      </div>
      <div class="stat-box">
        <span>Framework 写行数</span>
        <strong>{{ stats.frameworkWriteRows }}</strong>
      </div>
      <div class="stat-box">
        <span>Traceable 异常行数</span>
        <strong>{{ stats.traceableExceptionRows }}</strong>
      </div>
      <div class="stat-box">
        <span>Framework 异常行数</span>
        <strong>{{ stats.frameworkExceptionRows }}</strong>
      </div>
      <div v-if="props.report.data.summary?.timed_rows !== undefined" class="stat-box">
        <span>带时序信息</span>
        <strong>{{ props.report.data.summary?.timed_rows ?? 0 }}</strong>
      </div>
    </div>

    <div class="table-scroll">
      <table class="doctor-table">
        <thead>
          <tr>
            <th>Hart</th>
            <th>Raw</th>
            <th>Kind</th>
            <th>Slot</th>
            <th>PC</th>
            <th>ASM</th>
            <th>寄存器写</th>
            <th>内存写</th>
            <th>异常</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(row, index) in props.report.data.rows ?? []" :key="`${props.report.id}-${index}`">
            <td>{{ row.hart_id }}</td>
            <td>{{ row.raw_index }}</td>
            <td>{{ row.kind }}</td>
            <td>{{ row.trace_slot_label }}</td>
            <td>{{ formatHex(row.pc) }}</td>
            <td>{{ row.asm }}</td>
            <td>{{ formatRegisterWrites(row.register_writes) }}</td>
            <td>{{ formatMemoryWrites(row.memory_writes) }}</td>
            <td>{{ formatExceptions(row.exceptions) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>
