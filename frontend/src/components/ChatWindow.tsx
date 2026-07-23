import { MessageBubble } from './MessageBubble';
import type { ChatMessage } from '../types';

type ChatWindowProps = {
  messages: ChatMessage[];
  isStreaming: boolean;
};

export function ChatWindow({ messages, isStreaming }: ChatWindowProps) {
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

      {isStreaming && (
        <div className="thinking">
          <i />
          <i />
          <i />
          <span>正在为您规划旅行方案</span>
        </div>
      )}
    </section>
  );
}
