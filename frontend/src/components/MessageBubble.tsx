import type { ChatMessage } from '../types';

type MessageBubbleProps = {
  message: ChatMessage;
};

export function MessageBubble({ message }: MessageBubbleProps) {
  return (
    <article className={`message message--${message.role}`}>
      <div className="message__meta">
        {message.role === 'user' ? '您' : '旅游助手'}
      </div>
      <div className="message__content">{message.content}</div>
    </article>
  );
}
