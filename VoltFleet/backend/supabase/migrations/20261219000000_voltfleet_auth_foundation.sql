create extension if not exists pgcrypto;

create type company_role as enum ('company_manager', 'driver');
create type membership_status as enum ('active', 'inactive');

create table public.companies (
  id uuid primary key default gen_random_uuid(),
  company_id text not null unique,
  company_name text not null,
  company_email text not null,
  company_phone text not null,
  address text not null,
  city text not null,
  state text not null,
  country text not null,
  company_type text not null,
  fleet_size integer not null check (fleet_size >= 1),
  gst_number text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  full_name text not null,
  email text,
  phone text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table public.company_members (
  id uuid primary key default gen_random_uuid(),
  company_id uuid not null references public.companies(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  role public.company_role not null,
  status public.membership_status not null default 'active',
  created_at timestamptz not null default now(),
  unique (company_id, user_id)
);

create table public.driver_credentials (
  id uuid primary key default gen_random_uuid(),
  company_id uuid not null references public.companies(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  driver_id text not null,
  created_at timestamptz not null default now(),
  unique (company_id, driver_id),
  unique (company_id, user_id)
);

create table public.vehicles (
  id uuid primary key default gen_random_uuid(),
  company_id uuid not null references public.companies(id) on delete cascade,
  vehicle_number text not null,
  vehicle_model text,
  battery_capacity numeric,
  current_battery_percentage numeric check (current_battery_percentage between 0 and 100),
  assigned_driver_id uuid references auth.users(id) on delete set null,
  status text not null default 'active',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (company_id, vehicle_number)
);

create index company_members_user_idx on public.company_members(user_id);
create index company_members_company_idx on public.company_members(company_id);
create index driver_credentials_company_driver_idx on public.driver_credentials(company_id, driver_id);
create index vehicles_company_idx on public.vehicles(company_id);
create index vehicles_driver_idx on public.vehicles(assigned_driver_id);

create or replace function public.generate_company_id()
returns text
language plpgsql
set search_path = ''
as $$
declare
  candidate text;
begin
  loop
    candidate := 'VF-' ||
      upper(substr(md5(gen_random_uuid()::text), 1, 3)) || '-' ||
      upper(substr(md5(gen_random_uuid()::text), 1, 6));
    exit when not exists (select 1 from public.companies c where c.company_id = candidate);
  end loop;
  return candidate;
end;
$$;

create or replace function public.is_company_member(p_company_id uuid)
returns boolean
language sql
stable
security definer
set search_path = ''
as $$
  select exists (
    select 1
    from public.company_members cm
    where cm.company_id = p_company_id
      and cm.user_id = auth.uid()
      and cm.status = 'active'
  );
$$;

create or replace function public.is_company_manager(p_company_id uuid)
returns boolean
language sql
stable
security definer
set search_path = ''
as $$
  select exists (
    select 1
    from public.company_members cm
    where cm.company_id = p_company_id
      and cm.user_id = auth.uid()
      and cm.role = 'company_manager'
      and cm.status = 'active'
  );
$$;

revoke all on function public.generate_company_id() from public;
revoke all on function public.is_company_member(uuid) from public;
revoke all on function public.is_company_manager(uuid) from public;
grant execute on function public.is_company_member(uuid) to authenticated;
grant execute on function public.is_company_manager(uuid) to authenticated;

create or replace function public.complete_company_registration(
  p_user_id uuid,
  p_company_name text,
  p_company_email text,
  p_company_phone text,
  p_address text,
  p_city text,
  p_state text,
  p_country text,
  p_company_type text,
  p_fleet_size integer,
  p_gst_number text,
  p_manager_full_name text,
  p_manager_email text,
  p_manager_phone text
)
returns json
language plpgsql
security definer
set search_path = ''
as $$
declare
  v_company public.companies;
begin
  if auth.uid() is null or auth.uid() <> p_user_id then
    raise exception 'Authenticated identity mismatch';
  end if;

  if exists (
    select 1 from public.companies c
    where lower(c.company_email) = lower(p_company_email)
  ) then
    raise exception 'Company already registered';
  end if;

  if exists (
    select 1 from public.company_members cm
    where cm.user_id = p_user_id
  ) then
    raise exception 'Account already registered';
  end if;

  insert into public.companies (
    company_id, company_name, company_email, company_phone, address,
    city, state, country, company_type, fleet_size, gst_number
  )
  values (
    public.generate_company_id(), p_company_name, p_company_email, p_company_phone, p_address,
    p_city, p_state, p_country, p_company_type, p_fleet_size, nullif(p_gst_number, '')
  )
  returning * into v_company;

  insert into public.profiles (id, full_name, email, phone)
  values (p_user_id, p_manager_full_name, p_manager_email, p_manager_phone)
  on conflict (id) do update set
    full_name = excluded.full_name,
    email = excluded.email,
    phone = excluded.phone,
    updated_at = now();

  insert into public.company_members (company_id, user_id, role, status)
  values (v_company.id, p_user_id, 'company_manager', 'active');

  return json_build_object(
    'id', v_company.id,
    'company_id', v_company.company_id,
    'company_name', v_company.company_name,
    'company_email', v_company.company_email
  );
end;
$$;

revoke all on function public.complete_company_registration(
  uuid,text,text,text,text,text,text,text,text,integer,text,text,text,text
) from public;
grant execute on function public.complete_company_registration(
  uuid,text,text,text,text,text,text,text,text,integer,text,text,text,text
) to authenticated;

create or replace function public.create_company_driver(
  p_requesting_user_id uuid,
  p_company_id uuid,
  p_user_id uuid,
  p_full_name text,
  p_email text,
  p_phone text,
  p_driver_id text,
  p_vehicle_id uuid
)
returns json
language plpgsql
security definer
set search_path = ''
as $$
declare
  v_driver_id text;
begin
  if auth.uid() is not null and auth.uid() <> p_requesting_user_id then
    raise exception 'Authenticated identity mismatch';
  end if;

  if not exists (
    select 1
    from public.company_members cm
    where cm.company_id = p_company_id
      and cm.user_id = p_requesting_user_id
      and cm.role = 'company_manager'
      and cm.status = 'active'
  ) then
    raise exception 'Manager access required';
  end if;

  v_driver_id := upper(p_driver_id);
  if exists (
    select 1 from public.driver_credentials dc
    where dc.company_id = p_company_id and dc.driver_id = v_driver_id
  ) then
    raise exception 'Driver ID already exists';
  end if;

  insert into public.profiles (id, full_name, email, phone)
  values (p_user_id, p_full_name, p_email, p_phone);

  insert into public.company_members (company_id, user_id, role, status)
  values (p_company_id, p_user_id, 'driver', 'active');

  insert into public.driver_credentials (company_id, user_id, driver_id)
  values (p_company_id, p_user_id, v_driver_id);

  if p_vehicle_id is not null then
    update public.vehicles
    set assigned_driver_id = p_user_id, updated_at = now()
    where id = p_vehicle_id and company_id = p_company_id;
  end if;

  return json_build_object(
    'user_id', p_user_id,
    'driver_id', v_driver_id,
    'full_name', p_full_name
  );
end;
$$;

revoke all on function public.create_company_driver(uuid,uuid,uuid,text,text,text,text,uuid) from public;
grant execute on function public.create_company_driver(uuid,uuid,uuid,text,text,text,text,uuid) to authenticated;

create or replace function public.prevent_identity_mutation()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
  if tg_op = 'UPDATE' then
    if tg_table_name = 'companies' and old.company_id is distinct from new.company_id then
      raise exception 'Company ID is immutable';
    end if;
    if tg_table_name = 'company_members' and (
      old.role is distinct from new.role or
      old.company_id is distinct from new.company_id or
      old.user_id is distinct from new.user_id
    ) then
      raise exception 'Membership identity fields are immutable';
    end if;
    if tg_table_name = 'driver_credentials' and (
      old.driver_id is distinct from new.driver_id or
      old.company_id is distinct from new.company_id or
      old.user_id is distinct from new.user_id
    ) then
      raise exception 'Driver identity fields are immutable';
    end if;
  end if;
  return new;
end;
$$;

create trigger companies_company_id_immutable
before update on public.companies
for each row execute function public.prevent_identity_mutation();

create trigger company_members_identity_immutable
before update on public.company_members
for each row execute function public.prevent_identity_mutation();

create trigger driver_credentials_identity_immutable
before update on public.driver_credentials
for each row execute function public.prevent_identity_mutation();

alter table public.companies enable row level security;
alter table public.profiles enable row level security;
alter table public.company_members enable row level security;
alter table public.driver_credentials enable row level security;
alter table public.vehicles enable row level security;

create policy profiles_select_self on public.profiles
for select to authenticated
using (id = auth.uid());

create policy profiles_update_self on public.profiles
for update to authenticated
using (id = auth.uid())
with check (id = auth.uid());

create policy company_members_select_own on public.company_members
for select to authenticated
using (user_id = auth.uid() or public.is_company_manager(company_id));

create policy companies_select_members on public.companies
for select to authenticated
using (public.is_company_member(id));

create policy vehicles_select_members on public.vehicles
for select to authenticated
using (
  public.is_company_member(company_id)
  and (
    public.is_company_manager(company_id)
    or assigned_driver_id = auth.uid()
  )
);

create policy vehicles_manager_mutation on public.vehicles
for all to authenticated
using (public.is_company_manager(company_id))
with check (public.is_company_manager(company_id));

create policy driver_credentials_select_manager on public.driver_credentials
for select to authenticated
using (public.is_company_manager(company_id));
