import React, { createContext, useCallback, useContext, useMemo, useState } from 'react';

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
  isSigningIn: boolean;
  signIn: (role: UserRole, identifier: string, password: string) => Promise<SignInResult>;
  signOut: () => void;
};

const AuthContext = createContext<AuthContextValue | null>(null);

function deriveDisplayName(role: UserRole, identifier: string): string {
  const trimmed = identifier.trim();
  if (trimmed.includes('@')) {
    const localPart = trimmed.split('@')[0] ?? '';
    const formatted = localPart
      .split(/[._-]+/)
      .filter(Boolean)
      .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
      .join(' ');
    if (formatted.length > 0) {
      return formatted;
    }
  }
  return role === 'driver' ? `Driver ${trimmed.toUpperCase()}` : `Manager ${trimmed.toUpperCase()}`;
}

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [isSigningIn, setIsSigningIn] = useState(false);

  const signIn = useCallback(
    async (role: UserRole, identifier: string, password: string): Promise<SignInResult> => {
      const cleanId = identifier.trim();
      const cleanPassword = password;

      if (!cleanId) {
        return {
          ok: false,
          error:
            role === 'driver'
              ? 'Please enter your Driver ID or phone number.'
              : 'Please enter your Manager email or ID.',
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
        // Local demo authentication until Supabase credentials are configured.
        // Replace with supabase.auth.signInWithPassword + expo-secure-store persistence.
        await new Promise((resolve) => setTimeout(resolve, 450));

        setUser({
          id: cleanId,
          role,
          displayName: deriveDisplayName(role, cleanId),
          identifier: cleanId,
        });
        return { ok: true };
      } finally {
        setIsSigningIn(false);
      }
    },
    []
  );

  const signOut = useCallback(() => {
    setUser(null);
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      isSigningIn,
      signIn,
      signOut,
    }),
    [user, isSigningIn, signIn, signOut]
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
