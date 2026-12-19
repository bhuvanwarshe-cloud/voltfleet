import { CheckCircle2, Mail, ShieldCheck, X } from 'lucide-react-native';
import { useEffect, useState } from 'react';
import {
  KeyboardAvoidingView,
  Modal,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';

import { Palette, Radii, Shadows } from '@/constants/theme';
import { supabase } from '@/lib/supabase';
import type { UserRole } from '@/context/auth-context';

type ForgotPasswordModalProps = {
  visible: boolean;
  role: UserRole;
  initialIdentifier?: string;
  onClose: () => void;
};

export function ForgotPasswordModal({
  visible,
  role,
  initialIdentifier = '',
  onClose,
}: ForgotPasswordModalProps) {
  const [value, setValue] = useState(initialIdentifier);
  const [submitted, setSubmitted] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (visible) {
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setValue(initialIdentifier);
      setSubmitted(false);
      setError(null);
    }
  }, [visible, initialIdentifier]);

  const isDriver = role === 'driver';

  const handleSubmit = async () => {
    const trimmed = value.trim();
    if (!trimmed) {
      setError(
        isDriver
          ? 'Enter your Driver ID or registered phone number.'
          : 'Enter your Manager email or employee ID.'
      );
      return;
    }
    if (!isDriver) {
      if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(trimmed)) {
        setError('Enter a valid manager email address.');
        return;
      }
      const { error: resetError } = await supabase.auth.resetPasswordForEmail(trimmed);
      if (resetError) {
        setError('Could not send password reset instructions.');
        return;
      }
    }
    setError(null);
    setSubmitted(true);
  };

  return (
    <Modal
      visible={visible}
      transparent
      animationType="fade"
      statusBarTranslucent
      onRequestClose={onClose}>
      <KeyboardAvoidingView
        behavior={Platform.OS === 'ios' ? 'padding' : 'height'}
        style={styles.backdrop}>
        <Pressable
          accessibilityLabel="Close password reset dialog"
          style={StyleSheet.absoluteFill}
          onPress={onClose}
        />

        <View accessibilityViewIsModal style={styles.sheet}>
          <View style={styles.headerRow}>
            <View style={styles.headerBadge}>
              {submitted ? (
                <CheckCircle2 size={20} color={Palette.success} strokeWidth={2.2} />
              ) : (
                <ShieldCheck size={20} color={Palette.primary} strokeWidth={2.2} />
              )}
            </View>
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Close"
              hitSlop={10}
              onPress={onClose}
              style={({ pressed }) => [styles.closeBtn, pressed && styles.pressed]}>
              <X size={18} color={Palette.inkMuted} strokeWidth={2.2} />
            </Pressable>
          </View>

          {submitted ? (
            <View style={styles.body}>
              <Text style={styles.title}>Request Sent</Text>
              <Text style={styles.description}>
                {isDriver
                  ? `A reset request for ${value.trim()} has been logged. Your fleet dispatcher will share a temporary PIN shortly.`
                  : `If ${value.trim()} matches an active manager account, password reset instructions have been sent.`}
              </Text>
              <Pressable
                accessibilityRole="button"
                onPress={onClose}
                style={({ pressed }) => [styles.primaryBtn, pressed && styles.primaryBtnPressed]}>
                <Text style={styles.primaryBtnText}>Back to Sign In</Text>
              </Pressable>
            </View>
          ) : (
            <View style={styles.body}>
              <Text style={styles.title}>
                {isDriver ? 'Reset Driver PIN' : 'Reset Manager Password'}
              </Text>
              <Text style={styles.description}>
                {isDriver
                  ? 'Enter your Driver ID or registered phone number to notify your hub dispatcher.'
                  : 'Enter your registered work email or ID to receive a reset link.'}
              </Text>

              <View style={styles.fieldGroup}>
                <Text style={styles.fieldLabel}>
                  {isDriver ? 'Driver ID or Phone' : 'Manager Email or ID'}
                </Text>
                <View style={[styles.inputWrap, error ? styles.inputError : null]}>
                  <Mail size={18} color={Palette.inkSubtle} strokeWidth={2} />
                  <TextInput
                    value={value}
                    onChangeText={(text) => {
                      setValue(text);
                      if (error) setError(null);
                    }}
                    placeholder={
                      isDriver ? 'DRV-104 or +91 98765 43210' : 'priya.sharma@voltfleet.in'
                    }
                    placeholderTextColor={Palette.inkSubtle}
                    autoCapitalize={isDriver ? 'characters' : 'none'}
                    autoCorrect={false}
                    keyboardType={isDriver ? 'default' : 'email-address'}
                    returnKeyType="done"
                    onSubmitEditing={handleSubmit}
                    style={styles.input}
                  />
                </View>
                {error ? <Text style={styles.errorText}>{error}</Text> : null}
              </View>

              <View style={styles.actions}>
                <Pressable
                  accessibilityRole="button"
                  onPress={onClose}
                  style={({ pressed }) => [styles.secondaryBtn, pressed && styles.pressed]}>
                  <Text style={styles.secondaryBtnText}>Cancel</Text>
                </Pressable>
                <Pressable
                  accessibilityRole="button"
                  onPress={handleSubmit}
                  style={({ pressed }) => [
                    styles.primaryBtn,
                    styles.actionFlex,
                    pressed && styles.primaryBtnPressed,
                  ]}>
                  <Text style={styles.primaryBtnText}>
                    {isDriver ? 'Request Reset' : 'Send Link'}
                  </Text>
                </Pressable>
              </View>
            </View>
          )}
        </View>
      </KeyboardAvoidingView>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: 'rgba(15, 23, 42, 0.42)',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 20,
  },
  sheet: {
    width: '100%',
    maxWidth: 400,
    backgroundColor: Palette.surface,
    borderRadius: Radii.card,
    padding: 24,
    borderWidth: 1,
    borderColor: Palette.border,
    gap: 16,
    ...Shadows.card,
  },
  headerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  headerBadge: {
    width: 44,
    height: 44,
    borderRadius: Radii.lg,
    backgroundColor: Palette.primaryTint,
    alignItems: 'center',
    justifyContent: 'center',
  },
  closeBtn: {
    width: 36,
    height: 36,
    borderRadius: Radii.pill,
    backgroundColor: Palette.surfaceMuted,
    alignItems: 'center',
    justifyContent: 'center',
  },
  body: {
    gap: 14,
  },
  title: {
    fontSize: 20,
    lineHeight: 26,
    fontWeight: '700',
    color: Palette.ink,
    letterSpacing: -0.3,
  },
  description: {
    fontSize: 14,
    lineHeight: 20,
    color: Palette.inkMuted,
  },
  fieldGroup: {
    gap: 6,
    marginTop: 2,
  },
  fieldLabel: {
    fontSize: 12,
    lineHeight: 16,
    fontWeight: '600',
    color: Palette.ink,
  },
  inputWrap: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    backgroundColor: Palette.surfaceMuted,
    borderWidth: 1,
    borderColor: Palette.border,
    borderRadius: Radii.md,
    paddingHorizontal: 14,
    height: 48,
  },
  inputError: {
    borderColor: Palette.error,
    backgroundColor: Palette.errorTint,
  },
  input: {
    flex: 1,
    fontSize: 14,
    color: Palette.ink,
    paddingVertical: 0,
  },
  errorText: {
    fontSize: 12,
    lineHeight: 16,
    color: Palette.error,
    fontWeight: '500',
  },
  actions: {
    flexDirection: 'row',
    gap: 10,
    marginTop: 4,
  },
  actionFlex: {
    flex: 1,
  },
  secondaryBtn: {
    height: 48,
    paddingHorizontal: 18,
    borderRadius: Radii.md,
    backgroundColor: Palette.surfaceMuted,
    borderWidth: 1,
    borderColor: Palette.border,
    alignItems: 'center',
    justifyContent: 'center',
  },
  secondaryBtnText: {
    fontSize: 14,
    fontWeight: '600',
    color: Palette.inkSecondary,
  },
  primaryBtn: {
    height: 48,
    paddingHorizontal: 18,
    borderRadius: Radii.md,
    backgroundColor: Palette.primary,
    alignItems: 'center',
    justifyContent: 'center',
    ...Shadows.pill,
  },
  primaryBtnPressed: {
    backgroundColor: Palette.primaryDark,
  },
  primaryBtnText: {
    fontSize: 14,
    fontWeight: '600',
    color: Palette.surface,
  },
  pressed: {
    opacity: 0.72,
  },
});
