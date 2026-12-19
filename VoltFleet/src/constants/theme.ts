/**
 * Below are the colors that are used in the app. The colors are defined in the light and dark mode.
 * There are many other ways to style your app. For example, [Nativewind](https://www.nativewind.dev/), [Tamagui](https://tamagui.dev/), [unistyles](https://unistyl.es/), etc.
 */

import '@/global.css';

import { Platform } from 'react-native';

export const Palette = {
  // Primary fleet blue (from reference fleet app screenshot)
  primary: '#2563EB',
  primaryBright: '#2E6DF6',
  primaryDark: '#1D4ED8',
  primaryTint: '#EEF4FF',
  primaryTintBorder: '#D6E4FF',
  primaryShadow: '#2563EB',

  // Surfaces & neutrals
  canvas: '#F4F6F9',
  surface: '#FFFFFF',
  surfaceMuted: '#F3F5F8',
  surfaceSubtle: '#F8FAFC',
  border: '#E5E9F0',
  borderStrong: '#D2D9E4',

  // Typography inks
  ink: '#111827',
  inkSecondary: '#4B5563',
  inkMuted: '#6B7280',
  inkSubtle: '#9CA3AF',

  // Semantic accents (matching status indicators in screenshot)
  success: '#16A34A',
  successTint: '#ECFDF5',
  warning: '#F59E0B',
  warningTint: '#FFFBEB',
  error: '#DC2626',
  errorTint: '#FEF2F2',
  errorBorder: '#FECACA',
} as const;

export const Colors = {
  light: {
    text: Palette.ink,
    background: Palette.canvas,
    backgroundElement: Palette.surfaceMuted,
    backgroundSelected: Palette.primaryTint,
    textSecondary: Palette.inkMuted,
  },
  dark: {
    text: '#F9FAFB',
    background: '#0F172A',
    backgroundElement: '#1E293B',
    backgroundSelected: '#1E3A5F',
    textSecondary: '#94A3B8',
  },
} as const;

export const Radii = {
  sm: 8,
  md: 12,
  lg: 14,
  xl: 18,
  card: 22,
  pill: 9999,
} as const;

export const Shadows = {
  card: Platform.select({
    ios: {
      shadowColor: '#0F172A',
      shadowOffset: { width: 0, height: 8 },
      shadowOpacity: 0.06,
      shadowRadius: 20,
    },
    android: {
      elevation: 4,
    },
    default: {
      boxShadow: '0px 8px 24px rgba(15, 23, 42, 0.06)',
    },
  }),
  soft: Platform.select({
    ios: {
      shadowColor: '#0F172A',
      shadowOffset: { width: 0, height: 2 },
      shadowOpacity: 0.06,
      shadowRadius: 8,
    },
    android: {
      elevation: 2,
    },
    default: {
      boxShadow: '0px 2px 8px rgba(15, 23, 42, 0.06)',
    },
  }),
  primaryGlow: Platform.select({
    ios: {
      shadowColor: Palette.primaryShadow,
      shadowOffset: { width: 0, height: 6 },
      shadowOpacity: 0.28,
      shadowRadius: 14,
    },
    android: {
      elevation: 5,
    },
    default: {
      boxShadow: '0px 6px 18px rgba(37, 99, 235, 0.28)',
    },
  }),
  pill: Platform.select({
    ios: {
      shadowColor: Palette.primaryShadow,
      shadowOffset: { width: 0, height: 3 },
      shadowOpacity: 0.24,
      shadowRadius: 6,
    },
    android: {
      elevation: 3,
    },
    default: {
      boxShadow: '0px 3px 10px rgba(37, 99, 235, 0.24)',
    },
  }),
} as const;

export type ThemeColor = keyof typeof Colors.light & keyof typeof Colors.dark;

export const Fonts = Platform.select({
  ios: {
    /** iOS `UIFontDescriptorSystemDesignDefault` */
    sans: 'system-ui',
    /** iOS `UIFontDescriptorSystemDesignSerif` */
    serif: 'ui-serif',
    /** iOS `UIFontDescriptorSystemDesignRounded` */
    rounded: 'ui-rounded',
    /** iOS `UIFontDescriptorSystemDesignMonospaced` */
    mono: 'ui-monospace',
  },
  default: {
    sans: 'normal',
    serif: 'serif',
    rounded: 'normal',
    mono: 'monospace',
  },
  web: {
    sans: 'var(--font-display)',
    serif: 'var(--font-serif)',
    rounded: 'var(--font-rounded)',
    mono: 'var(--font-mono)',
  },
});

export const Spacing = {
  half: 2,
  one: 4,
  two: 8,
  three: 16,
  four: 24,
  five: 32,
  six: 64,
} as const;

export const BottomTabInset = Platform.select({ ios: 50, android: 80 }) ?? 0;
export const MaxContentWidth = 800;
