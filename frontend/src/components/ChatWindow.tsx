import { useEffect, useRef } from 'react';
import { MessageBubble } from './MessageBubble';
import type { ChatMessage, ChatStatus, UsedMemoryItem } from '../types';

type ChatWindowProps = {
  messages: ChatMessage[];
  status: ChatStatus;
  statusHint?: string;
  onIgnoreMemoryOnce: (messageId: string, memoryId: string) => void;
  onPauseMemory: (messageId: string, memoryId: string) => void;
  onEditMemory: (messageId: string, memory: UsedMemoryItem) => void;
};

const getStatusText = (status: ChatStatus, statusHint?: string) => {
  if (status === 'connecting') return '正在连接多专家协作引擎';
  if (status === 'awaiting_user') return '请补充信息后继续';
  if (status === 'streaming') {
    return statusHint || '多专家协作规划中…';
  }
  return '';
};

export function ChatWindow({
  messages,
  status,
  statusHint,
  onIgnoreMemoryOnce,
  onPauseMemory,
  onEditMemory,
}: ChatWindowProps) {
  const containerRef = useRef<HTMLElement>(null);
  const thinkingText = getStatusText(status, statusHint);

  useEffect(() => {
    const container = containerRef.current;
    if (container) {
      container.scrollTop = container.scrollHeight;
    }
  }, [messages, thinkingText]);

  return (
    <section ref={containerRef} className="chat-window" aria-live="polite">
      {messages.length === 0 ? (
        <div className="empty-state">
          <div className="empty-icon">🏞️</div>
          <span>多专家协作</span>
          <h2>探索中国美景</h2>
          <p>
            偏好、天气交通、行程与成稿专家协同工作。输入目的地或具体问题，例如「杭州明天天气怎么样」。
          </p>
        </div>
      ) : (
        messages.map((message) => (
          <MessageBubble
            key={message.id}
            message={message}
            onIgnoreMemoryOnce={onIgnoreMemoryOnce}
            onPauseMemory={onPauseMemory}
            onEditMemory={onEditMemory}
          />
        ))
      )}

      {thinkingText && (
        <div className="thinking">
          <i />
          <i />
          <i />
          <span>{thinkingText}</span>
        </div>
      )}
    </section>
  );
}
