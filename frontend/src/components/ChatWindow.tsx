import { MessageBubble } from './MessageBubble';
import type { ChatMessage, ChatStatus } from '../types';

type ChatWindowProps = {
  messages: ChatMessage[];
  status: ChatStatus;
};

const getStatusText = (status: ChatStatus) => {
  if (status === 'connecting') return '正在连接旅行规划引擎';
  if (status === 'streaming') return '正在为您规划旅行方案';
  return '';
};

export function ChatWindow({ messages, status }: ChatWindowProps) {
  const thinkingText = getStatusText(status);

  return (
    <section className="chat-window" aria-live="polite">
      {messages.length === 0 ? (
        <div className="empty-state">
          <div className="empty-icon">🏞️</div>
          <span>AI 旅游助手</span>
          <h2>探索中国美景</h2>
          <p>输入您想去的目的地，我将为您提供详细的旅游攻略、景点推荐、美食指南和旅行建议。</p>
        </div>
      ) : (
        messages.map((message) => <MessageBubble key={message.id} message={message} />)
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
