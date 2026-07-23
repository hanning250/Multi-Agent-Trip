import { useMemo, useState } from 'react';
import { streamChat } from './api/chat';
import { ChatInput } from './components/ChatInput';
import { ChatWindow } from './components/ChatWindow';
import type { ChatMessage } from './types';

const createId = () => crypto.randomUUID();

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const sessionId = useMemo(() => createId(), []);

  const appendAssistantContent = (messageId: string, content: string) => {
    setMessages((current) =>
      current.map((message) =>
        message.id === messageId
          ? { ...message, content: message.content + content }
          : message,
      ),
    );
  };

  const handleSubmit = async (content: string) => {
    const userMessage: ChatMessage = {
      id: createId(),
      role: 'user',
      content,
    };
    const assistantMessage: ChatMessage = {
      id: createId(),
      role: 'assistant',
      content: '',
    };

    setError(null);
    setIsStreaming(true);
    setMessages((current) => [...current, userMessage, assistantMessage]);

    try {
      await streamChat(content, sessionId, (event) => {
        if (event.event === 'token') {
          appendAssistantContent(assistantMessage.id, event.data.content);
        }

        if (event.event === 'error') {
          setError(event.data.message);
          appendAssistantContent(assistantMessage.id, event.data.message);
        }
      });
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : '请求失败';
      setError(message);
      appendAssistantContent(assistantMessage.id, `\n${message}`);
    } finally {
      setIsStreaming(false);
    }
  };

  return (
    <main className="shell">
      <section className="hero-panel">
        <p className="eyebrow">LangGraph · RAG · FastAPI</p>
        <h1>畅游中国</h1>
        <p className="hero-copy">
          智能旅游规划助手，为您推荐国内热门景点，提供详细攻略、美食推荐和安全指南。让每一次旅行都充满惊喜。
        </p>
        <div className="status-card">
          <span className="status-dot" />
          <div>
            <strong>智能推荐引擎</strong>
            <small>基于知识库实时检索，提供精准建议</small>
          </div>
        </div>
      </section>

      <section className="chat-panel">
        <header className="chat-header">
          <div className="header-left">
            <div className="header-icon">旅</div>
            <div>
              <span>AI 助手</span>
              <h2>旅游规划顾问</h2>
            </div>
          </div>
          <code>{sessionId.slice(0, 8)}</code>
        </header>

        <ChatWindow messages={messages} isStreaming={isStreaming} />

        {error && <div className="error-banner">{error}</div>}

        <ChatInput disabled={isStreaming} onSubmit={handleSubmit} />
      </section>
    </main>
  );
}
