import { assigneeLabel } from '../agents';
import type { AgentPlanStep } from '../types';

type AgentProgressProps = {
  steps?: AgentPlanStep[];
  currentAssignee?: string;
};

const stepStatusText = (status: AgentPlanStep['status']) => {
  if (status === 'running') return '进行中';
  if (status === 'done') return '已完成';
  if (status === 'failed') return '失败';
  if (status === 'skipped') return '已跳过';
  return '等待中';
};

export function AgentProgress({ steps = [], currentAssignee }: AgentProgressProps) {
  if (steps.length === 0) return null;

  const running = steps.find((step) => step.status === 'running');
  const activeLabel = assigneeLabel(running?.assignee || currentAssignee);

  return (
    <div className="agent-progress" aria-live="polite">
      <div className="agent-progress__header">
        <strong>协作进度</strong>
        <small>{running ? `${activeLabel}处理中` : '调度完成'}</small>
      </div>
      <ol className="agent-progress__list">
        {steps.map((step) => (
          <li
            key={step.id || `${step.assignee}-${step.goal}`}
            className={`agent-progress__step agent-progress__step--${step.status}`}
          >
            <div className="agent-progress__step-top">
              <strong>{assigneeLabel(step.assignee)}</strong>
              <span>{stepStatusText(step.status)}</span>
            </div>
            <small>{step.goal || step.summary || '—'}</small>
            {step.summary && step.goal ? <em>{step.summary}</em> : null}
          </li>
        ))}
      </ol>
    </div>
  );
}
