-- 1. Enable pgvector
create extension if not exists vector;

-- 2. Track crawled pages and SHA-256 hashes for incremental diffing
create table if not exists pages (
    url text primary key,
    title text not null,
    content_type text not null,
    modified_gmt text,
    content_hash text not null,
    last_crawled_at timestamptz not null default now()
);

-- 3. Store metadata-aware chunks and 768-dim embeddings
create table if not exists chunks (
    id bigserial primary key,
    page_url text not null references pages(url) on delete cascade,
    chunk_index int not null,
    page_title text not null,
    section_heading text not null default '',
    content text not null,
    embedding vector(768) not null,
    unique (page_url, chunk_index)
);

-- 4. HNSW cosine-similarity index for fast vector search
create index if not exists chunks_embedding_hnsw_idx
    on chunks
    using hnsw (embedding vector_cosine_ops);

-- 5. Similarity search RPC (used in Milestone 3)
create or replace function match_chunks (
    query_embedding vector(768),
    match_count int default 5,
    min_similarity float default 0.0
)
returns table (
    id bigint,
    page_url text,
    page_title text,
    section_heading text,
    content text,
    similarity float
)
language sql stable
as $$
    select
        c.id,
        c.page_url,
        c.page_title,
        c.section_heading,
        c.content,
        1 - (c.embedding <=> query_embedding) as similarity
    from chunks c
    where 1 - (c.embedding <=> query_embedding) >= min_similarity
    order by c.embedding <=> query_embedding
    limit match_count;
$$;
alter table pages enable row level security;
alter table chunks enable row level security;

grant usage on schema public to service_role;
grant select, insert, update, delete on table public.pages, public.chunks to service_role;
grant usage, select on all sequences in schema public to service_role;
grant execute on function public.match_chunks(vector, int, float) to service_role;