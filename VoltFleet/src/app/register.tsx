import { Link, router } from 'expo-router';
import { ArrowLeft, Building2, CheckCircle2, Copy, ShieldCheck } from 'lucide-react-native';
import * as Clipboard from 'expo-clipboard';
import { useState } from 'react';
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Palette, Radii, Shadows } from '@/constants/theme';
import { apiUrl, supabase } from '@/lib/supabase';

type FormState = {
  companyName: string;
  companyEmail: string;
  companyPhone: string;
  address: string;
  city: string;
  state: string;
  country: string;
  companyType: string;
  fleetSize: string;
  gstNumber: string;
  managerFullName: string;
  managerEmail: string;
  managerPhone: string;
  password: string;
  confirmPassword: string;
};

const initialForm: FormState = {
  companyName: '',
  companyEmail: '',
  companyPhone: '',
  address: '',
  city: '',
  state: '',
  country: '',
  companyType: '',
  fleetSize: '',
  gstNumber: '',
  managerFullName: '',
  managerEmail: '',
  managerPhone: '',
  password: '',
  confirmPassword: '',
};

export default function RegisterScreen() {
  const [form, setForm] = useState(initialForm);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [companyId, setCompanyId] = useState<string | null>(null);
  const [verificationRequired, setVerificationRequired] = useState(false);

  const setField = (key: keyof FormState, value: string) => {
    setForm((current) => ({ ...current, [key]: value }));
    if (error) setError(null);
  };

  const validate = () => {
    const required: (keyof FormState)[] = [
      'companyName', 'companyEmail', 'companyPhone', 'address', 'city',
      'state', 'country', 'companyType', 'fleetSize',
      'managerFullName', 'managerEmail', 'managerPhone', 'password', 'confirmPassword',
    ];
    if (required.some((key) => !form[key].trim())) {
      return 'Please complete all required fields.';
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(form.companyEmail) ||
        !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(form.managerEmail)) {
      return 'Please enter valid company and manager email addresses.';
    }
    if (form.companyPhone.replace(/\D/g, '').length < 7 ||
        form.managerPhone.replace(/\D/g, '').length < 7) {
      return 'Please enter valid phone numbers.';
    }
    if (form.password.length < 8 || !/[A-Z]/.test(form.password) ||
        !/[a-z]/.test(form.password) || !/[0-9]/.test(form.password)) {
      return 'Password must be 8+ characters and include upper, lower, and numeric characters.';
    }
    if (form.password !== form.confirmPassword) {
      return 'Passwords do not match.';
    }
    return null;
  };

  const handleSubmit = async () => {
    const validationError = validate();
    if (validationError) {
      setError(validationError);
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const { data: signUpData, error: signUpError } = await supabase.auth.signUp({
        email: form.managerEmail.trim(),
        password: form.password,
        options: {
          data: { full_name: form.managerFullName.trim(), role: 'company_manager' },
        },
      });
      if (signUpError) {
        setError(signUpError.message);
        return;
      }
      if (!signUpData.session) {
        setVerificationRequired(true);
        return;
      }

      const response = await fetch(`${apiUrl}/api/auth/complete-company-registration`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${signUpData.session.access_token}`,
        },
        body: JSON.stringify({
          companyName: form.companyName,
          companyEmail: form.companyEmail,
          companyPhone: form.companyPhone,
          address: form.address,
          city: form.city,
          state: form.state,
          country: form.country,
          companyType: form.companyType,
          fleetSize: Number(form.fleetSize),
          gstNumber: form.gstNumber,
          managerFullName: form.managerFullName,
          managerEmail: form.managerEmail,
          managerPhone: form.managerPhone,
        }),
      });
      const result = await response.json();
      if (!response.ok) {
        setError(result.error || 'Could not complete company registration.');
        return;
      }
      setCompanyId(result.company.company_id);
    } catch {
      setError('Unable to connect. Check your connection and try again.');
    } finally {
      setLoading(false);
    }
  };

  const fields: { key: keyof FormState; label: string; placeholder: string; keyboard?: 'email-address' | 'phone-pad' | 'numeric'; secure?: boolean }[] = [
    { key: 'companyName', label: 'Company Name', placeholder: 'Volt Logistics Pvt. Ltd.' },
    { key: 'companyEmail', label: 'Company Email', placeholder: 'operations@company.com', keyboard: 'email-address' },
    { key: 'companyPhone', label: 'Company Phone', placeholder: '+91 98765 43210', keyboard: 'phone-pad' },
    { key: 'address', label: 'Company Address', placeholder: 'Street and building' },
    { key: 'city', label: 'City', placeholder: 'Pune' },
    { key: 'state', label: 'State', placeholder: 'Maharashtra' },
    { key: 'country', label: 'Country', placeholder: 'India' },
    { key: 'companyType', label: 'Company Type / Industry', placeholder: 'Electric delivery fleet' },
    { key: 'fleetSize', label: 'Approximate Fleet Size', placeholder: '25', keyboard: 'numeric' },
    { key: 'gstNumber', label: 'GST Number (optional)', placeholder: '22AAAAA0000A1Z5' },
    { key: 'managerFullName', label: 'Manager Full Name', placeholder: 'Priya Sharma' },
    { key: 'managerEmail', label: 'Manager Email', placeholder: 'priya@company.com', keyboard: 'email-address' },
    { key: 'managerPhone', label: 'Manager Phone', placeholder: '+91 98765 43210', keyboard: 'phone-pad' },
    { key: 'password', label: 'Password', placeholder: 'Create a password', secure: true },
    { key: 'confirmPassword', label: 'Confirm Password', placeholder: 'Repeat password', secure: true },
  ];

  if (companyId) {
    return (
      <SafeAreaView style={styles.safeArea}>
        <View style={styles.successContainer}>
          <View style={styles.successIcon}><CheckCircle2 size={30} color={Palette.surface} /></View>
          <Text style={styles.successTitle}>Company registered</Text>
          <Text style={styles.successDescription}>Use this unique Company ID for driver account access.</Text>
          <View style={styles.companyIdRow}>
            <Text style={styles.companyId}>{companyId}</Text>
            <Pressable accessibilityRole="button" onPress={() => Clipboard.setStringAsync(companyId)} style={styles.copyButton}>
              <Copy size={16} color={Palette.primary} />
            </Pressable>
          </View>
          <Pressable accessibilityRole="button" onPress={() => router.replace('/login')} style={styles.primaryButton}>
            <Text style={styles.primaryButtonText}>Return to Sign In</Text>
          </Pressable>
        </View>
      </SafeAreaView>
    );
  }

  return (
    <SafeAreaView style={styles.safeArea} edges={['top', 'bottom']}>
      <KeyboardAvoidingView style={styles.flex} behavior={Platform.OS === 'ios' ? 'padding' : 'height'}>
        <ScrollView contentContainerStyle={styles.scrollContent} keyboardShouldPersistTaps="handled">
          <View style={styles.container}>
            <View style={styles.header}>
              <Link href="/login" asChild>
                <Pressable accessibilityRole="button" style={styles.backButton}>
                  <ArrowLeft size={18} color={Palette.ink} />
                </Pressable>
              </Link>
              <View style={styles.headerText}>
                <Text style={styles.title}>Register your company</Text>
                <Text style={styles.subtitle}>Create the manager account for your fleet.</Text>
              </View>
              <View style={styles.headerIcon}><Building2 size={20} color={Palette.primary} /></View>
            </View>

            {verificationRequired ? (
              <View style={styles.notice}>
                <ShieldCheck size={18} color={Palette.primary} />
                <Text style={styles.noticeText}>Verify the manager email, then sign in to complete company onboarding.</Text>
              </View>
            ) : null}

            <View style={styles.section}>
              <Text style={styles.sectionTitle}>Company information</Text>
              {fields.slice(0, 10).map((field) => (
                <View key={field.key} style={styles.field}>
                  <Text style={styles.fieldLabel}>{field.label}</Text>
                  <TextInput
                    value={form[field.key]}
                    onChangeText={(value) => setField(field.key, value)}
                    placeholder={field.placeholder}
                    placeholderTextColor={Palette.inkSubtle}
                    keyboardType={field.keyboard}
                    style={styles.input}
                  />
                </View>
              ))}
            </View>

            <View style={styles.section}>
              <Text style={styles.sectionTitle}>Manager account</Text>
              {fields.slice(10).map((field) => (
                <View key={field.key} style={styles.field}>
                  <Text style={styles.fieldLabel}>{field.label}</Text>
                  <TextInput
                    value={form[field.key]}
                    onChangeText={(value) => setField(field.key, value)}
                    placeholder={field.placeholder}
                    placeholderTextColor={Palette.inkSubtle}
                    keyboardType={field.keyboard}
                    secureTextEntry={field.secure}
                    autoCapitalize="none"
                    style={styles.input}
                  />
                </View>
              ))}
            </View>

            {error ? <Text style={styles.error}>{error}</Text> : null}

            <Pressable accessibilityRole="button" disabled={loading} onPress={handleSubmit} style={[styles.primaryButton, loading && styles.disabled]}>
              {loading ? <ActivityIndicator size="small" color={Palette.surface} /> : <ShieldCheck size={18} color={Palette.surface} />}
              <Text style={styles.primaryButtonText}>{loading ? 'Creating account...' : 'Register Company'}</Text>
            </Pressable>
          </View>
        </ScrollView>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  flex: { flex: 1 },
  safeArea: { flex: 1, backgroundColor: Palette.canvas },
  scrollContent: { flexGrow: 1, padding: 20 },
  container: { width: '100%', maxWidth: 520, alignSelf: 'center', gap: 18 },
  header: { flexDirection: 'row', alignItems: 'center', gap: 12 },
  backButton: { width: 42, height: 42, borderRadius: Radii.md, backgroundColor: Palette.surface, borderWidth: 1, borderColor: Palette.border, alignItems: 'center', justifyContent: 'center' },
  headerText: { flex: 1 },
  title: { fontSize: 22, lineHeight: 28, fontWeight: '700', color: Palette.ink },
  subtitle: { fontSize: 13, lineHeight: 18, color: Palette.inkMuted, marginTop: 2 },
  headerIcon: { width: 42, height: 42, borderRadius: Radii.md, backgroundColor: Palette.primaryTint, alignItems: 'center', justifyContent: 'center' },
  notice: { flexDirection: 'row', gap: 10, alignItems: 'center', backgroundColor: Palette.primaryTint, borderWidth: 1, borderColor: Palette.primaryTintBorder, borderRadius: Radii.md, padding: 12 },
  noticeText: { flex: 1, color: Palette.inkSecondary, fontSize: 13, lineHeight: 18 },
  section: { backgroundColor: Palette.surface, borderRadius: Radii.card, borderWidth: 1, borderColor: Palette.border, padding: 16, gap: 12 },
  sectionTitle: { fontSize: 16, fontWeight: '700', color: Palette.ink, marginBottom: 2 },
  field: { gap: 6 },
  fieldLabel: { fontSize: 12, fontWeight: '600', color: Palette.ink },
  input: { height: 48, borderRadius: Radii.md, backgroundColor: Palette.surfaceMuted, borderWidth: 1, borderColor: Palette.border, paddingHorizontal: 12, color: Palette.ink, fontSize: 14 },
  error: { color: Palette.error, fontSize: 13, lineHeight: 18, fontWeight: '600' },
  primaryButton: { height: 52, borderRadius: Radii.lg, backgroundColor: Palette.primary, flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 8, ...Shadows.pill },
  primaryButtonText: { color: Palette.surface, fontSize: 15, fontWeight: '700' },
  disabled: { opacity: 0.72 },
  successContainer: { flex: 1, width: '100%', maxWidth: 420, alignSelf: 'center', justifyContent: 'center', alignItems: 'center', padding: 24, gap: 14 },
  successIcon: { width: 64, height: 64, borderRadius: 32, backgroundColor: Palette.primary, alignItems: 'center', justifyContent: 'center' },
  successTitle: { fontSize: 24, fontWeight: '700', color: Palette.ink },
  successDescription: { fontSize: 14, lineHeight: 20, color: Palette.inkMuted, textAlign: 'center' },
  companyIdRow: { width: '100%', height: 54, borderRadius: Radii.md, borderWidth: 1, borderColor: Palette.border, backgroundColor: Palette.surface, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: 16 },
  companyId: { fontSize: 16, fontWeight: '700', color: Palette.ink, letterSpacing: 0.5 },
  copyButton: { width: 36, height: 36, borderRadius: Radii.sm, backgroundColor: Palette.primaryTint, alignItems: 'center', justifyContent: 'center' },
});
