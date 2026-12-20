-- Apply ONLY to a dedicated Vincent Qwen Studio Supabase project.
-- Never apply to the existing Rupaiyya project.
create table if not exists public.studio_projects (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  name text not null,
  repository_full_name text,
  default_branch text not null default 'main',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.studio_tasks (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  project_id uuid not null references public.studio_projects(id) on delete cascade,
  prompt text not null,
  model_id text not null check (model_id in ('qwen/qwen3-coder:free', 'qwen/qwen3-coder-480b-a35b-instruct:free')),
  status text not null default 'queued' check (status in ('queued','running','paused','cancelled','succeeded','failed','awaiting_approval')),
  stage text not null default 'queued',
  progress integer not null default 0 check (progress between 0 and 100),
  base_sha char(40),
  branch_name text,
  commit_sha char(40),
  approval_status text not null default 'not_required' check (approval_status in ('not_required','pending','published','rejected')),
  idempotency_key text,
  result_summary text,
  result jsonb,
  lease_token_hash text,
  lease_expires_at timestamptz,
  attempt_count integer not null default 0 check (attempt_count >= 0),
  last_error_code text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (owner_id, idempotency_key)
);

create table if not exists public.studio_task_events (
  id bigint generated always as identity primary key,
  owner_id uuid not null references auth.users(id) on delete cascade,
  task_id uuid not null references public.studio_tasks(id) on delete cascade,
  event_type text not null,
  detail jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);

create table if not exists public.studio_provider_usage (
  id bigint generated always as identity primary key,
  owner_id uuid not null references auth.users(id) on delete cascade,
  task_id uuid references public.studio_tasks(id) on delete set null,
  provider text not null check (provider = 'openrouter'),
  model_id text not null check (model_id in ('qwen/qwen3-coder:free', 'qwen/qwen3-coder-480b-a35b-instruct:free')),
  request_id text,
  cost_usd numeric(12,8) not null check (cost_usd = 0),
  prompt_tokens integer not null default 0 check (prompt_tokens >= 0),
  completion_tokens integer not null default 0 check (completion_tokens >= 0),
  recorded_at timestamptz not null default now()
);

create index if not exists studio_tasks_owner_status_idx on public.studio_tasks(owner_id, status, created_at);
create index if not exists studio_task_events_task_idx on public.studio_task_events(task_id, created_at);
create index if not exists studio_usage_owner_time_idx on public.studio_provider_usage(owner_id, recorded_at desc);

alter table public.studio_projects enable row level security;
alter table public.studio_tasks enable row level security;
alter table public.studio_task_events enable row level security;
alter table public.studio_provider_usage enable row level security;

create policy "owner manages own studio projects" on public.studio_projects
  for all using (auth.uid() = owner_id) with check (auth.uid() = owner_id);
create policy "owner manages own studio tasks" on public.studio_tasks
  for all using (auth.uid() = owner_id) with check (auth.uid() = owner_id);
create policy "owner reads own studio task events" on public.studio_task_events
  for select using (auth.uid() = owner_id);
create policy "owner reads own provider usage" on public.studio_provider_usage
  for select using (auth.uid() = owner_id);

-- Event and usage writes should be performed by a trusted server-side service role,
-- never by the browser. Do not expose the service-role key to clients.
-- Durable task execution/checkpoints are currently held in the isolated Worker DO;
-- this schema is a prepared Supabase audit/storage contract, not an activated backend.
