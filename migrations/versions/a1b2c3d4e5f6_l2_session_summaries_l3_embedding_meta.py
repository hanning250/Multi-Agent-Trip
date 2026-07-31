"""phase2: session_summaries (L2), memory_embeddings (L3 meta), memory_usage_logs

Phase 2 新增三张表：
- session_summaries: L2 滚动会话摘要，每 10 轮触发一次 LLM 生成，MySQL 持久化
- memory_embeddings: L3 向量索引元数据（向量本体存 Chroma）
- memory_usage_logs: 记忆使用审计日志（Phase 5 衰减算法用）

Revision ID: a1b2c3d4e5f6
Revises: 28005d2b5d5b
Create Date: 2026-07-31
"""
from alembic import op
import sqlalchemy as sa


revision = 'a1b2c3d4e5f6'
down_revision = '28005d2b5d5b'
branch_labels = None
depends_on = None


def upgrade():
    # ---------- session_summaries ----------
    op.create_table(
        'session_summaries',
        sa.Column('id', sa.String(length=64), nullable=False),
        sa.Column('session_id', sa.String(length=64), nullable=False),
        sa.Column('user_id', sa.String(length=64), nullable=False),
        sa.Column('summary_text', sa.Text(), nullable=False),
        sa.Column('covered_msg_count', sa.Float(), nullable=False, server_default='0'),
        # MySQL TEXT/BLOB cannot have a DEFAULT value.
        sa.Column('covered_msg_ids', sa.Text(), nullable=False),
        sa.Column('model_name', sa.String(length=128), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('updated_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['session_id'], ['chat_sessions.id'], ),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('idx_sum_session_created', 'session_summaries', ['session_id', 'created_at'], unique=False)
    op.create_index('idx_sum_user_updated',    'session_summaries', ['user_id', 'updated_at'], unique=False)
    op.create_index(op.f('ix_session_summaries_session_id'), 'session_summaries', ['session_id'], unique=False)
    op.create_index(op.f('ix_session_summaries_user_id'),    'session_summaries', ['user_id'], unique=False)

    # ---------- memory_embeddings ----------
    op.create_table(
        'memory_embeddings',
        sa.Column('id', sa.String(length=64), nullable=False),
        sa.Column('memory_id', sa.String(length=64), nullable=False),
        sa.Column('user_id', sa.String(length=64), nullable=False),
        sa.Column('embedding_model', sa.String(length=128), nullable=False),
        sa.Column('chroma_id', sa.String(length=128), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['memory_id'], ['memories.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('memory_id', name='uq_memory_embeddings_memory_id'),
    )
    op.create_index('idx_emb_memory_id', 'memory_embeddings', ['memory_id'], unique=False)
    op.create_index('idx_emb_user_id',   'memory_embeddings', ['user_id'], unique=False)

    # ---------- memory_usage_logs ----------
    op.create_table(
        'memory_usage_logs',
        sa.Column('id', sa.BigInteger(), nullable=False, autoincrement=True),
        sa.Column('memory_id', sa.String(length=64), nullable=False),
        sa.Column('user_id', sa.String(length=64), nullable=False),
        sa.Column('session_id', sa.String(length=64), nullable=True),
        sa.Column('query_text', sa.Text(), nullable=True),
        sa.Column('used_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['memory_id'], ['memories.id'], ),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('idx_usage_memory_used', 'memory_usage_logs', ['memory_id', 'used_at'], unique=False)
    op.create_index('idx_usage_user_used',   'memory_usage_logs', ['user_id', 'used_at'], unique=False)
    op.create_index(op.f('ix_memory_usage_logs_memory_id'),  'memory_usage_logs', ['memory_id'], unique=False)
    op.create_index(op.f('ix_memory_usage_logs_user_id'),    'memory_usage_logs', ['user_id'], unique=False)
    op.create_index(op.f('ix_memory_usage_logs_session_id'), 'memory_usage_logs', ['session_id'], unique=False)


def downgrade():
    # memory_usage_logs
    op.drop_index(op.f('ix_memory_usage_logs_session_id'), table_name='memory_usage_logs')
    op.drop_index(op.f('ix_memory_usage_logs_user_id'),    table_name='memory_usage_logs')
    op.drop_index(op.f('ix_memory_usage_logs_memory_id'),  table_name='memory_usage_logs')
    op.drop_index('idx_usage_user_used',   table_name='memory_usage_logs')
    op.drop_index('idx_usage_memory_used', table_name='memory_usage_logs')
    op.drop_table('memory_usage_logs')

    # memory_embeddings
    op.drop_index('idx_emb_user_id',   table_name='memory_embeddings')
    op.drop_index('idx_emb_memory_id', table_name='memory_embeddings')
    op.drop_constraint('uq_memory_embeddings_memory_id', 'memory_embeddings', type_='unique')
    op.drop_table('memory_embeddings')

    # session_summaries
    op.drop_index(op.f('ix_session_summaries_user_id'),    table_name='session_summaries')
    op.drop_index(op.f('ix_session_summaries_session_id'), table_name='session_summaries')
    op.drop_index('idx_sum_user_updated',    table_name='session_summaries')
    op.drop_index('idx_sum_session_created', table_name='session_summaries')
    op.drop_table('session_summaries')
