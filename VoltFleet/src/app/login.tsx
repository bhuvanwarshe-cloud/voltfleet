import Constants from 'expo-constants';
import { Link } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import {
  AlertCircle,
  Eye,
  EyeOff,
  IdCard,
  Lock,
  LogIn,
  Mail,
  ShieldCheck,
  Zap,
} from 'lucide-react-native';
import { useRef, useState } from 'react';
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  type TextInputInstance,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { ForgotPasswordModal } from '@/components/login/forgot-password-modal';
import { RoleSwitcher } from '@/components/login/role-switcher';
import { Palette, Radii, Shadows } from '@/constants/theme';
import { useAuth, type UserRole } from '@/context/auth-context';

const ROLE_COPY: Record<
  UserRole,
  {
    idLabel: string;
    idPlaceholder: string;
    ctaLabel: string;
    hint: string;
  }
> = {
  driver: {
    idLabel: 'Driver ID',
    idPlaceholder: 'DRV-104',
    ctaLabel: 'Sign In as Driver',
    hint: 'Drivers access assigned deliveries, live EV battery, and optimized routes.',
  },
  manager: {
    idLabel: 'Manager Email or ID',
    idPlaceholder: 'priya.sharma@voltfleet.in',
    ctaLabel: 'Sign In as Manager',
    hint: 'Managers access fleet telemetry, order dispatch, and charging optimization.',
  },
};

function getPlatformLabel(): string {
  if (Platform.OS === 'android') return 'Android';
  if (Platform.OS === 'ios') return 'iOS';
  return 'Web';
}

export default function LoginScreen() {
  const { signIn, isSigningIn } = useAuth();

  const [role, setRole] = useState<UserRole>('driver');
  const [companyId, setCompanyId] = useState('');
  const [driverId, setDriverId] = useState('');
  const [managerId, setManagerId] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [focusedField, setFocusedField] = useState<'id' | 'password' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [forgotVisible, setForgotVisible] = useState(false);

  const passwordInputRef = useRef<TextInputInstance>(null);

  const isDriver = role === 'driver';
  const copy = ROLE_COPY[role];
  const currentIdentifier = isDriver ? driverId : managerId;
  const appVersion = Constants.expoConfig?.version ?? '1.0.0';

  const handleRoleChange = (nextRole: UserRole) => {
    setRole(nextRole);
    setError(null);
  };

  const handleIdentifierChange = (text: string) => {
    if (isDriver) {
      setDriverId(text);
    } else {
      setManagerId(text);
    }
    if (error) setError(null);
  };

  const handleSubmit = async () => {
    if (isSigningIn) return;
    setError(null);
    if (isDriver && !companyId.trim()) {
      setError('Please enter your Company ID.');
      return;
    }
    const result = await signIn(role, currentIdentifier, password, companyId);
    if (!result.ok) {
      setError(result.error);
    }
  };

  return (
    <SafeAreaView style={styles.safeArea} edges={['top', 'bottom']}>
      <StatusBar style="dark" />
      <KeyboardAvoidingView
        style={styles.flex}
        behavior={Platform.OS === 'ios' ? 'padding' : 'height'}>
        <ScrollView
          contentContainerStyle={styles.scrollContent}
          keyboardShouldPersistTaps="handled"
          showsVerticalScrollIndicator={false}>
          <View style={styles.container}>
            {/* Top Brand Header */}
            <View style={styles.brandHeader}>
              <View style={styles.logoHalo}>
                <View style={styles.logoBadge}>
                  <Zap size={28} color={Palette.surface} fill={Palette.surface} strokeWidth={1.8} />
                </View>
              </View>
              <View style={styles.brandTextGroup}>
                <Text style={styles.brandTitle}>VoltFleet</Text>
                <Text style={styles.brandSubtitle}>EV Fleet &amp; Charging Optimization</Text>
              </View>
            </View>

            {/* Centered Auth Card */}
            <View style={styles.card}>
              <RoleSwitcher value={role} onChange={handleRoleChange} disabled={isSigningIn} />

              <View style={styles.form}>
                {isDriver ? (
                  <View style={styles.fieldGroup}>
                    <Text style={styles.fieldLabel}>Company ID</Text>
                    <View
                      style={[
                        styles.inputWrapper,
                        focusedField === 'id' && companyId.length === 0 && styles.inputWrapperFocused,
                      ]}>
                      <ShieldCheck
                        size={18}
                        strokeWidth={2}
                        color={companyId ? Palette.primary : Palette.inkSubtle}
                      />
                      <TextInput
                        value={companyId}
                        onChangeText={(text) => {
                          setCompanyId(text);
                          if (error) setError(null);
                        }}
                        placeholder="VF-IND-8K2P9X"
                        placeholderTextColor={Palette.inkSubtle}
                        autoCapitalize="characters"
                        autoCorrect={false}
                        returnKeyType="next"
                        editable={!isSigningIn}
                        accessibilityLabel="Company ID"
                        style={styles.input}
                      />
                    </View>
                  </View>
                ) : null}
                {/* Identifier Field */}
                <View style={styles.fieldGroup}>
                  <Text style={styles.fieldLabel}>{copy.idLabel}</Text>
                  <View
                    style={[
                      styles.inputWrapper,
                      focusedField === 'id' && styles.inputWrapperFocused,
                    ]}>
                    {isDriver ? (
                      <IdCard
                        size={18}
                        strokeWidth={2}
                        color={focusedField === 'id' ? Palette.primary : Palette.inkSubtle}
                      />
                    ) : (
                      <Mail
                        size={18}
                        strokeWidth={2}
                        color={focusedField === 'id' ? Palette.primary : Palette.inkSubtle}
                      />
                    )}
                    <TextInput
                      value={currentIdentifier}
                      onChangeText={handleIdentifierChange}
                      onFocus={() => setFocusedField('id')}
                      onBlur={() => setFocusedField((prev) => (prev === 'id' ? null : prev))}
                      placeholder={copy.idPlaceholder}
                      placeholderTextColor={Palette.inkSubtle}
                      autoCapitalize={isDriver ? 'characters' : 'none'}
                      autoCorrect={false}
                      keyboardType={isDriver ? 'default' : 'email-address'}
                      textContentType={isDriver ? 'username' : 'emailAddress'}
                      autoComplete={isDriver ? 'username' : 'email'}
                      returnKeyType="next"
                      onSubmitEditing={() => passwordInputRef.current?.focus()}
                      editable={!isSigningIn}
                      accessibilityLabel={copy.idLabel}
                      style={styles.input}
                    />
                  </View>
                </View>

                {/* Password Field */}
                <View style={styles.fieldGroup}>
                  <View style={styles.labelRow}>
                    <Text style={styles.fieldLabel}>Password</Text>
                    <Pressable
                      accessibilityRole="button"
                      hitSlop={8}
                      disabled={isSigningIn}
                      onPress={() => setForgotVisible(true)}
                      style={({ pressed }) => pressed && styles.linkPressed}>
                      <Text style={styles.forgotLink}>Forgot password?</Text>
                    </Pressable>
                  </View>
                  <View
                    style={[
                      styles.inputWrapper,
                      focusedField === 'password' && styles.inputWrapperFocused,
                    ]}>
                    <Lock
                      size={18}
                      strokeWidth={2}
                      color={focusedField === 'password' ? Palette.primary : Palette.inkSubtle}
                    />
                    <TextInput
                      ref={passwordInputRef}
                      value={password}
                      onChangeText={(text) => {
                        setPassword(text);
                        if (error) setError(null);
                      }}
                      onFocus={() => setFocusedField('password')}
                      onBlur={() => setFocusedField((prev) => (prev === 'password' ? null : prev))}
                      placeholder="Enter your password"
                      placeholderTextColor={Palette.inkSubtle}
                      secureTextEntry={!showPassword}
                      autoCapitalize="none"
                      autoCorrect={false}
                      textContentType="password"
                      autoComplete="password"
                      returnKeyType="go"
                      onSubmitEditing={handleSubmit}
                      editable={!isSigningIn}
                      accessibilityLabel="Password"
                      style={styles.input}
                    />
                    <Pressable
                      accessibilityRole="button"
                      accessibilityLabel={showPassword ? 'Hide password' : 'Show password'}
                      hitSlop={8}
                      onPress={() => setShowPassword((prev) => !prev)}
                      style={({ pressed }) => [styles.eyeButton, pressed && styles.linkPressed]}>
                      {showPassword ? (
                        <EyeOff size={18} strokeWidth={2} color={Palette.inkMuted} />
                      ) : (
                        <Eye size={18} strokeWidth={2} color={Palette.inkMuted} />
                      )}
                    </Pressable>
                  </View>
                </View>

                {/* Inline Validation Error */}
                {error ? (
                  <View accessibilityRole="alert" style={styles.errorBanner}>
                    <AlertCircle size={16} strokeWidth={2.2} color={Palette.error} />
                    <Text style={styles.errorText}>{error}</Text>
                  </View>
                ) : null}

                {/* Primary Submit CTA */}
                <Pressable
                  accessibilityRole="button"
                  accessibilityState={{ disabled: isSigningIn, busy: isSigningIn }}
                  disabled={isSigningIn}
                  onPress={handleSubmit}
                  style={({ pressed }) => [
                    styles.submitButton,
                    pressed && styles.submitButtonPressed,
                    isSigningIn && styles.submitButtonBusy,
                  ]}>
                  {isSigningIn ? (
                    <ActivityIndicator size="small" color={Palette.surface} />
                  ) : (
                    <LogIn size={18} strokeWidth={2.2} color={Palette.surface} />
                  )}
                  <Text style={styles.submitLabel}>
                    {isSigningIn ? 'Signing In...' : copy.ctaLabel}
                  </Text>
                </Pressable>
              </View>

              {/* Quick Role / Hub Info Note */}
              <View style={styles.infoNote}>
                <View style={styles.infoIconBadge}>
                  <ShieldCheck size={16} strokeWidth={2.2} color={Palette.primary} />
                </View>
                <Text style={styles.infoText}>{copy.hint}</Text>
              </View>
              {role === 'manager' ? (
                <Link href="/register" asChild>
                  <Pressable accessibilityRole="link" style={styles.registerLink}>
                    <Text style={styles.registerLinkText}>Register a new company</Text>
                  </Pressable>
                </Link>
              ) : null}
            </View>

            {/* Footer */}
            <View style={styles.footer}>
              <Text style={styles.footerMeta}>
                VoltFleet Logistics · {getPlatformLabel()} v{appVersion}
              </Text>
              <Text style={styles.footerTagline}>Electric Fleet OS</Text>
            </View>
          </View>
        </ScrollView>
      </KeyboardAvoidingView>

      <ForgotPasswordModal
        visible={forgotVisible}
        role={role}
        initialIdentifier={currentIdentifier}
        onClose={() => setForgotVisible(false)}
      />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  flex: {
    flex: 1,
  },
  safeArea: {
    flex: 1,
    backgroundColor: Palette.canvas,
  },
  scrollContent: {
    flexGrow: 1,
    paddingHorizontal: 20,
    paddingVertical: 28,
    justifyContent: 'center',
  },
  container: {
    flexGrow: 1,
    width: '100%',
    maxWidth: 420,
    alignSelf: 'center',
    justifyContent: 'space-between',
    gap: 28,
  },
  brandHeader: {
    alignItems: 'center',
    gap: 14,
    paddingTop: 12,
  },
  logoHalo: {
    width: 76,
    height: 76,
    borderRadius: 24,
    backgroundColor: Palette.surface,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: Palette.primaryTintBorder,
    ...Shadows.soft,
  },
  logoBadge: {
    width: 58,
    height: 58,
    borderRadius: 17,
    backgroundColor: Palette.primary,
    alignItems: 'center',
    justifyContent: 'center',
    ...Shadows.primaryGlow,
  },
  brandTextGroup: {
    alignItems: 'center',
    gap: 4,
  },
  brandTitle: {
    fontSize: 28,
    lineHeight: 34,
    fontWeight: '700',
    letterSpacing: -0.5,
    color: Palette.ink,
  },
  brandSubtitle: {
    fontSize: 14,
    lineHeight: 20,
    fontWeight: '400',
    color: Palette.inkMuted,
    textAlign: 'center',
  },
  card: {
    backgroundColor: Palette.surface,
    borderRadius: Radii.card,
    padding: 24,
    gap: 22,
    borderWidth: 1,
    borderColor: Palette.border,
    ...Shadows.card,
  },
  form: {
    gap: 16,
  },
  fieldGroup: {
    gap: 7,
  },
  labelRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  fieldLabel: {
    fontSize: 12,
    lineHeight: 16,
    fontWeight: '600',
    letterSpacing: 0.15,
    color: Palette.ink,
  },
  forgotLink: {
    fontSize: 12,
    lineHeight: 16,
    fontWeight: '600',
    color: Palette.primary,
  },
  linkPressed: {
    opacity: 0.65,
  },
  inputWrapper: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    height: 50,
    paddingLeft: 14,
    paddingRight: 8,
    borderRadius: Radii.md,
    backgroundColor: Palette.surfaceMuted,
    borderWidth: 1,
    borderColor: Palette.border,
  },
  inputWrapperFocused: {
    backgroundColor: Palette.surface,
    borderColor: Palette.primary,
    ...Platform.select({
      ios: {
        shadowColor: Palette.primary,
        shadowOffset: { width: 0, height: 0 },
        shadowOpacity: 0.14,
        shadowRadius: 6,
      },
      default: {
        boxShadow: '0px 0px 0px 3px rgba(37, 99, 235, 0.12)',
      },
      android: {},
    }),
  },
  input: {
    flex: 1,
    height: '100%',
    fontSize: 14,
    color: Palette.ink,
    paddingVertical: 0,
  },
  eyeButton: {
    width: 38,
    height: 38,
    borderRadius: Radii.sm,
    alignItems: 'center',
    justifyContent: 'center',
  },
  errorBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingVertical: 10,
    paddingHorizontal: 12,
    borderRadius: Radii.md,
    backgroundColor: Palette.errorTint,
    borderWidth: 1,
    borderColor: Palette.errorBorder,
  },
  errorText: {
    flex: 1,
    fontSize: 13,
    lineHeight: 18,
    fontWeight: '500',
    color: Palette.error,
  },
  submitButton: {
    marginTop: 4,
    height: 52,
    borderRadius: Radii.lg,
    backgroundColor: Palette.primary,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    ...Shadows.primaryGlow,
  },
  submitButtonPressed: {
    backgroundColor: Palette.primaryDark,
    transform: [{ scale: 0.99 }],
  },
  submitButtonBusy: {
    opacity: 0.88,
  },
  submitLabel: {
    fontSize: 15,
    lineHeight: 20,
    fontWeight: '600',
    color: Palette.surface,
    letterSpacing: 0.1,
  },
  infoNote: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    padding: 12,
    borderRadius: Radii.lg,
    backgroundColor: Palette.primaryTint,
    borderWidth: 1,
    borderColor: Palette.primaryTintBorder,
  },
  infoIconBadge: {
    width: 32,
    height: 32,
    borderRadius: 10,
    backgroundColor: Palette.surface,
    alignItems: 'center',
    justifyContent: 'center',
    ...Shadows.soft,
  },
  infoText: {
    flex: 1,
    fontSize: 12.5,
    lineHeight: 18,
    fontWeight: '400',
    color: Palette.inkSecondary,
  },
  registerLink: {
    alignItems: 'center',
    paddingVertical: 4,
  },
  registerLinkText: {
    fontSize: 13,
    lineHeight: 18,
    fontWeight: '600',
    color: Palette.primary,
  },
  footer: {
    alignItems: 'center',
    gap: 4,
    paddingBottom: 8,
  },
  footerMeta: {
    fontSize: 12,
    lineHeight: 16,
    color: Palette.inkMuted,
  },
  footerTagline: {
    fontSize: 12,
    lineHeight: 16,
    fontWeight: '600',
    color: Palette.primary,
  },
});
