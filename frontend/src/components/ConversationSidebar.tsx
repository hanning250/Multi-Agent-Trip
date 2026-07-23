import type { ConversationSummary } from '../api/conversation';

const shortSessionName = (sessionId: string) => {
  if (sessionId.length <= 22) return sessionId;
  return `${sessionId.slice(0, 18)}...`;
};

type ConversationSidebarProps = {
  activeSessionId: string;
  conversations: ConversationSummary[];
  isLoading: boolean;
  onRefresh: () => void;
  onSelect: (sessionId: string) => void;
  onDelete: (sessionId: string) => void;
};

export function ConversationSidebar({
  activeSessionId,
  conversations,
  isLoading,
  onRefresh,
  onSelect,
  onDelete,
}: ConversationSidebarProps) {
  return (
    <aside className="conversation-sidebar">
      <header className="conversation-sidebar__header">
        <span>历史对话</span>
        <button type="button" onClick={onRefresh} disabled={isLoading}>
          {isLoading ? '刷新中' : '刷新'}
        </button>
      </header>

      <div className="conversation-list">
        {conversations.length === 0 ? (
          <div className="conversation-empty">暂无历史会话</div>
        ) : (
          conversations.map((conversation) => (
            <div
              key={conversation.session_id}
              className={
                conversation.session_id === activeSessionId
                  ? 'conversation-item conversation-item--active'
                  : 'conversation-item'
              }
            >
              <button
                type="button"
                className="conversation-item__main"
                title={conversation.session_id}
                onClick={() => onSelect(conversation.session_id)}
              >
                <span className="conversation-item__icon">☏</span>
                <span className="conversation-item__title">
                  {shortSessionName(conversation.title || conversation.session_id)}
                </span>
              </button>
              <button
                type="button"
                className="conversation-item__delete"
                aria-label="删除历史会话"
                onClick={() => onDelete(conversation.session_id)}
              >
                ×
              </button>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}