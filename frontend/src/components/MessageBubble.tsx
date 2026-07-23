import { ExplainPanel } from './ExplainPanel';
import type { ChatMessage, UsedMemoryItem } from '../types';

const formatTime = (iso: string) => {
  const date = new Date(iso);
  const now = new Date();
  const sameDay =
    date.getFullYear() === now.getFullYear() &&
    date.getMonth() === now.getMonth() &&
    date.getDate() === now.getDate();
  const hh = String(date.getHours()).padStart(2, '0');
  const mm = String(date.getMinutes()).padStart(2, '0');
  if (sameDay) return `${hh}:${mm}`;
  const mo = String(date.getMonth() + 1).padStart(2, '0');
  const dd = String(date.getDate()).padStart(2, '0');
  return `${mo}-${dd} ${hh}:${mm}`;
};

type MessageBubbleProps = {
  message: ChatMessage;
  onIgnoreMemoryOnce: (messageId: string, memoryId: string) => void;
  onPauseMemory: (messageId: string, memoryId: string) => void;
  onEditMemory: (messageId: string, memory: UsedMemoryItem) => void;
};

export function MessageBubble({
  message,
  onIgnoreMemoryOnce,
  onPauseMemory,
  onEditMemory,
}: MessageBubbleProps) {
  return (
    <article className={`message message--${message.role}`}>
      <div className="message__meta">
        <span>{message.role === 'user' ? '您' : '旅游助手'}</span>
        <span className="message__time">{formatTime(message.created_at)}</span>
      </div>
      <div className="message__content">{message.content}</div>
      {message.role === 'assistant' && (
        <ExplainPanel
          explain={message.explain}
          toolStatuses={message.tool_statuses}
          onIgnoreMemoryOnce={(memoryId) => onIgnoreMemoryOnce(message.id, memoryId)}
          onPauseMemory={(memoryId) => onPauseMemory(message.id, memoryId)}
          onEditMemory={(memory) => onEditMemory(message.id, memory)}
        />
      )}
    </article>
  );
}
