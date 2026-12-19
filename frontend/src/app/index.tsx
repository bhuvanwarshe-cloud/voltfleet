import { StatusBar } from 'expo-status-bar';
import { BatteryCharging, LogOut, MapPin, ShieldCheck, Truck, Zap } from 'lucide-react-native';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Palette, Radii, Shadows } from '@/constants/theme';
import { useAuth } from '@/context/auth-context';

export default function HomeScreen() {
  const { user, signOut } = useAuth();

  if (!user) {
    return null;
  }

  const isDriver = user.role === 'driver';

  return (
    <SafeAreaView style={styles.safeArea} edges={['top', 'bottom']}>
      <StatusBar style="dark" />
      <View style={styles.container}>
        {/* Header echoing reference fleet app */}
        <View style={styles.header}>
          <View style={styles.headerText}>
            <Text style={styles.subtitle}>
              {isDriver ? 'Driver Portal' : 'Manager Portal'}
            </Text>
            <Text style={styles.title}>Hello, {user.displayName}</Text>
          </View>
          <View style={styles.avatarBadge}>
            {isDriver ? (
              <Truck size={20} strokeWidth={2.2} color={Palette.primary} />
            ) : (
              <ShieldCheck size={20} strokeWidth={2.2} color={Palette.primary} />
            )}
          </View>
        </View>

        {/* Session Card */}
        <View style={styles.card}>
          <View style={styles.cardHeader}>
            <View style={styles.brandIcon}>
              <Zap size={18} color={Palette.surface} fill={Palette.surface} strokeWidth={1.8} />
            </View>
            <View style={styles.cardHeaderText}>
              <Text style={styles.cardTitle}>VoltFleet Session Active</Text>
              <Text style={styles.cardMeta}>Signed in locally (demo mode)</Text>
            </View>
          </View>

          <View style={styles.detailList}>
            <View style={styles.detailRow}>
              <Text style={styles.detailLabel}>Role</Text>
              <View style={styles.rolePill}>
                <Text style={styles.rolePillText}>{isDriver ? 'Driver' : 'Manager'}</Text>
              </View>
            </View>
            <View style={styles.detailRow}>
              <Text style={styles.detailLabel}>Account ID</Text>
              <Text style={styles.detailValue}>{user.identifier}</Text>
            </View>
          </View>

          <View style={styles.statusBanner}>
            {isDriver ? (
              <MapPin size={16} strokeWidth={2.2} color={Palette.surface} />
            ) : (
              <BatteryCharging size={16} strokeWidth={2.2} color={Palette.surface} />
            )}
            <Text style={styles.statusBannerText}>
              {isDriver
                ? 'Ready for route & delivery screens'
                : 'Ready for fleet telemetry & charging screens'}
            </Text>
          </View>
        </View>

        <Pressable
          accessibilityRole="button"
          onPress={signOut}
          style={({ pressed }) => [styles.signOutButton, pressed && styles.pressed]}>
          <LogOut size={18} strokeWidth={2.2} color={Palette.inkSecondary} />
          <Text style={styles.signOutText}>Sign Out to Switch Role</Text>
        </Pressable>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    backgroundColor: Palette.canvas,
  },
  container: {
    flex: 1,
    width: '100%',
    maxWidth: 440,
    alignSelf: 'center',
    paddingHorizontal: 20,
    paddingVertical: 24,
    gap: 20,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 12,
  },
  headerText: {
    flex: 1,
    gap: 2,
  },
  subtitle: {
    fontSize: 13,
    lineHeight: 18,
    fontWeight: '500',
    color: Palette.inkMuted,
  },
  title: {
    fontSize: 22,
    lineHeight: 28,
    fontWeight: '700',
    letterSpacing: -0.3,
    color: Palette.ink,
  },
  avatarBadge: {
    width: 44,
    height: 44,
    borderRadius: Radii.pill,
    backgroundColor: Palette.surface,
    borderWidth: 1,
    borderColor: Palette.border,
    alignItems: 'center',
    justifyContent: 'center',
    ...Shadows.soft,
  },
  card: {
    backgroundColor: Palette.surface,
    borderRadius: Radii.card,
    padding: 20,
    gap: 18,
    borderWidth: 1,
    borderColor: Palette.border,
    ...Shadows.card,
  },
  cardHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
  },
  brandIcon: {
    width: 38,
    height: 38,
    borderRadius: 12,
    backgroundColor: Palette.primary,
    alignItems: 'center',
    justifyContent: 'center',
  },
  cardHeaderText: {
    flex: 1,
    gap: 2,
  },
  cardTitle: {
    fontSize: 16,
    lineHeight: 22,
    fontWeight: '700',
    color: Palette.ink,
  },
  cardMeta: {
    fontSize: 12,
    lineHeight: 16,
    color: Palette.inkMuted,
  },
  detailList: {
    gap: 10,
  },
  detailRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: Palette.surfaceMuted,
    borderRadius: Radii.md,
    paddingHorizontal: 14,
    paddingVertical: 12,
  },
  detailLabel: {
    fontSize: 13,
    fontWeight: '500',
    color: Palette.inkMuted,
  },
  detailValue: {
    fontSize: 13,
    fontWeight: '600',
    color: Palette.ink,
  },
  rolePill: {
    backgroundColor: Palette.primaryTint,
    borderRadius: Radii.pill,
    paddingHorizontal: 10,
    paddingVertical: 3,
    borderWidth: 1,
    borderColor: Palette.primaryTintBorder,
  },
  rolePillText: {
    fontSize: 12,
    fontWeight: '600',
    color: Palette.primary,
  },
  statusBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    backgroundColor: Palette.primary,
    borderRadius: Radii.md,
    paddingHorizontal: 14,
    paddingVertical: 12,
    ...Shadows.pill,
  },
  statusBannerText: {
    flex: 1,
    fontSize: 13,
    fontWeight: '600',
    color: Palette.surface,
  },
  signOutButton: {
    marginTop: 'auto',
    height: 50,
    borderRadius: Radii.lg,
    backgroundColor: Palette.surface,
    borderWidth: 1,
    borderColor: Palette.border,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    ...Shadows.soft,
  },
  signOutText: {
    fontSize: 14,
    fontWeight: '600',
    color: Palette.inkSecondary,
  },
  pressed: {
    opacity: 0.72,
  },
});
