import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from 'react';
import { apiUrl, supabase } from '@/lib/supabase';

export type UserRole = 'driver' | 'manager';

export type AuthUser = {
  id: string;
  role: UserRole;
  displayName: string;
  identifier: string;
};

export type SignInResult = { ok: true } | { ok: false; error: string };

type AuthContextValue = {
  user: AuthUser | null;
  isRestoringSession: boolean;
  isSigningIn: boolean;
  signIn: (role: UserRole, identifier: string, password: string, companyId?: string) => Promise<SignInResult>;
  signOut: () => Promise<void>;
};

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [isRestoringSession, setIsRestoringSession] = useState(true);
  const [isSigningIn, setIsSigningIn] = useState(false);

  const loadUser = useCallback(async () => {
    const { data } = await supabase.auth.getSession();
    const session = data.session;
    if (!session) {
      setUser(null);
      return;
    }

    const [{ data: profile }, { data: membership }] = await Promise.all([
      supabase.from('profiles').select('full_name').eq('id', session.user.id).maybeSingle(),
      supabase
        .from('company_members')
        .select('role, status')
        .eq('user_id', session.user.id)
        .eq('status', 'active')
        .maybeSingle(),
    ]);

    if (!membership) {
      await supabase.auth.signOut();
      setUser(null);
      return;
    }

    if (membership.role === 'company_manager') {
      setUser(null);
      await supabase.auth.signOut();
      return;
    }

    const { data: credential } = await supabase
      .from('driver_credentials')
      .select('driver_id')
      .eq('user_id', session.user.id)
      .maybeSingle();

    setUser({
      id: session.user.id,
      role: 'driver',
      displayName: profile?.full_name || 'Driver',
      identifier: credential?.driver_id || 'Driver',
    });
  }, []);

  useEffect(() => {
    // Session restoration is an asynchronous external-store synchronization.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void loadUser().finally(() => setIsRestoringSession(false));

    const { data } = supabase.auth.onAuthStateChange((_event, session) => {
      if (!session) {
        setUser(null);
      } else {
        void loadUser();
      }
    });
    return () => data.subscription.unsubscribe();
  }, [loadUser]);

  const signIn = useCallback(
    async (
      role: UserRole,
      identifier: string,
      password: string,
      companyId?: string
    ): Promise<SignInResult> => {
      const cleanId =
        role === 'driver'
          ? identifier.trim().toUpperCase()
          : identifier.trim().toLowerCase();
      const cleanPassword = password;

      if (!cleanId) {
        return {
          ok: false,
          error: role === 'driver' ? 'Please enter your Driver ID.' : 'Please enter your Manager email.',
        };
      }

      if (cleanId.includes('@') && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(cleanId)) {
        return {
          ok: false,
          error: 'Please enter a valid email address.',
        };
      }

      if (cleanPassword.length < 4) {
        return {
          ok: false,
          error: 'Password must be at least 4 characters.',
        };
      }

      setIsSigningIn(true);
      try {
        if (role === 'driver') {
          if (!companyId?.trim()) {
            return { ok: false, error: 'Please enter your Company ID.' };
          }
          const response = await fetch(`${apiUrl}/api/auth/driver-login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              companyId: companyId.trim().toUpperCase(),
              driverId: cleanId,
              password: cleanPassword,
            }),
          });
          const result = await response.json();
          if (!response.ok || !result.session) {
            return { ok: false, error: result.error || 'Invalid credentials.' };
          }
          await supabase.auth.setSession({
            access_token: result.session.access_token,
            refresh_token: result.session.refresh_token,
          });
          await loadUser();
          return { ok: true };
        }

        if (!cleanId.includes('@') || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(cleanId)) {
          return { ok: false, error: 'Please enter a valid manager email address.' };
        }

        const { data, error } = await supabase.auth.signInWithPassword({
          email: cleanId,
          password: cleanPassword,
        });
        if (error || !data.session) {
          return { ok: false, error: 'Invalid email or password.' };
        }

        const { data: membership } = await supabase
          .from('company_members')
          .select('role')
          .eq('user_id', data.user.id)
          .eq('status', 'active')
          .maybeSingle();

        if (membership?.role !== 'company_manager') {
          await supabase.auth.signOut();
          return {
            ok: false,
            error: 'Manager operations are available through the VoltFleet web dashboard.',
          };
        }

        await loadUser();
        return { ok: true };
      } catch {
        return { ok: false, error: 'Unable to connect. Check your connection and try again.' };
      } finally {
        setIsSigningIn(false);
      }
    },
    [loadUser]
  );

  const signOut = useCallback(async () => {
    await supabase.auth.signOut();
    setUser(null);
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      isRestoringSession,
      isSigningIn,
      signIn,
      signOut,
    }),
    [user, isRestoringSession, isSigningIn, signIn, signOut]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used inside an AuthProvider.');
  }
  return context;
}
