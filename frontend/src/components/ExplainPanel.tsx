import type { AgentPlanStep, ExplainState, ToolStatusItem, UsedMemoryItem } from '../types';

type ExplainPanelProps = {
  explain?: ExplainState;
  toolStatuses?: ToolStatusItem[];
  planSteps?: AgentPlanStep[];
  onIgnoreMemoryOnce: (memoryId: string) => void;
  onPauseMemory: (memoryId: string) => void;
  onEditMemory: (memory: UsedMemoryItem) => void;
};

const statusText = (status: ToolStatusItem['status']) => {
  if (status === 'running') return '查询中';
  if (status === 'done') return '已完成';
  return '需重试';
};

const hasExplainContent = (explain?: ExplainState) =>
  Boolean(
    explain &&
      (explain.capabilities.length > 0 ||
        explain.evidence.length > 0 ||
        explain.timeline.length > 0 ||
        explain.memories_used.length > 0),
  );

export function ExplainPanel({
  explain,
  toolStatuses = [],
  planSteps = [],
  onIgnoreMemoryOnce,
  onPauseMemory,
  onEditMemory,
}: ExplainPanelProps) {
  if (!hasExplainContent(explain) && toolStatuses.length === 0) return null;

  const hasRunningTool = toolStatuses.some((item) => item.status === 'running');
  const hasRunningAgent = planSteps.some((step) => step.status === 'running');
  const shouldOpen = hasRunningTool || hasRunningAgent;

  return (
    <details className="explain-panel" open={shouldOpen}>
      <summary>
        <span>本次依据与过程</span>
        <small>可展开查看，默认不打扰</small>
      </summary>

      {toolStatuses.length > 0 && (
        <section className="explain-section">
          <h3>工具状态</h3>
          <div className="tool-status-list">
            {toolStatuses.map((item) => (
              <div key={item.tool_name} className={`tool-status tool-status--${item.status}`}>
                <span>{item.label}</span>
                <strong>{statusText(item.status)}</strong>
                <small>{item.summary || item.action}</small>
              </div>
            ))}
          </div>
        </section>
      )}

      {explain?.capabilities.length ? (
        <section className="explain-section">
          <h3>本次使用</h3>
          <div className="capability-list">
            {explain.capabilities.map((item) => (
              <div key={item.id} className="capability-card">
                <strong>{item.label}</strong>
                <span>{item.detail}</span>
              </div>
            ))}
          </div>
        </section>
      ) : null}

      {explain?.evidence.length ? (
        <section className="explain-section">
          <h3>依据</h3>
          <ul className="evidence-list">
            {explain.evidence.map((item) => (
              <li key={item.id}>
                <strong>{item.label}</strong>
                <span>{item.content}</span>
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      {explain?.memories_used.length ? (
        <section className="explain-section">
          <h3>使用的偏好</h3>
          <div className="memory-use-list">
            {explain.memories_used.map((memory) => (
              <div key={memory.id} className="memory-use-card">
                <div>
                  <strong>{memory.type_label}</strong>
                  <span>{memory.content}</span>
                  {memory.correction === 'ignored_once' && <small>本次已忽略</small>}
                  {memory.correction === 'paused' && <small>以后将暂停使用</small>}
                </div>
                <div className="memory-actions">
                  <button type="button" onClick={() => onIgnoreMemoryOnce(memory.id)}>
                    这次不适用
                  </button>
                  <button type="button" onClick={() => onPauseMemory(memory.id)}>
                    以后不要使用
                  </button>
                  <button type="button" onClick={() => onEditMemory(memory)}>
                    修改偏好
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>
      ) : null}

      {explain?.timeline.length ? (
        <section className="explain-section">
          <h3>过程时间线</h3>
          <ol className="timeline-list">
            {explain.timeline.map((step) => (
              <li key={step.id} className={`timeline-step timeline-step--${step.status}`}>
                <strong>{step.title}</strong>
                <span>{step.detail}</span>
              </li>
            ))}
          </ol>
        </section>
      ) : null}
    </details>
  );
}
