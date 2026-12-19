import { ShieldCheck, Truck } from 'lucide-react-native';
import { useEffect, useState } from 'react';
import { LayoutChangeEvent, Platform, Pressable, StyleSheet, Text, View, type ViewStyle } from 'react-native';
import Animated, {
  Easing,
  useAnimatedStyle,
  useSharedValue,
  withTiming,
} from 'react-native-reanimated';

import { Palette, Radii, Shadows } from '@/constants/theme';
import type { UserRole } from '@/context/auth-context';

const TRACK_PADDING = 4;
const SEGMENT_GAP = 4;

type RoleSwitcherProps = {
  value: UserRole;
  onChange: (role: UserRole) => void;
  disabled?: boolean;
};

export function RoleSwitcher({ value, onChange, disabled = false }: RoleSwitcherProps) {
  const [segmentWidth, setSegmentWidth] = useState(0);
  const activeIndex = useSharedValue(value === 'driver' ? 0 : 1);

  useEffect(() => {
    activeIndex.value = withTiming(value === 'driver' ? 0 : 1, {
      duration: 200,
      easing: Easing.out(Easing.cubic),
    });
  }, [activeIndex, value]);

  const handleLayout = (event: LayoutChangeEvent) => {
    const innerWidth = event.nativeEvent.layout.width - TRACK_PADDING * 2 - SEGMENT_GAP;
    if (innerWidth > 0) {
      setSegmentWidth(innerWidth / 2);
    }
  };

  const indicatorStyle = useAnimatedStyle(() => ({
    transform: [{ translateX: activeIndex.value * (segmentWidth + SEGMENT_GAP) }],
    width: segmentWidth,
  }));

  const isDriver = value === 'driver';

  return (
    <View style={styles.wrapper}>
      <Text style={styles.label}>Select Role</Text>
      <View
        accessibilityRole="tablist"
        accessibilityLabel="Login role"
        onLayout={handleLayout}
        style={styles.track}>
        {segmentWidth > 0 && <Animated.View style={[styles.activePill, indicatorStyle]} />}

        <Pressable
          accessibilityRole="tab"
          accessibilityState={{ selected: isDriver, disabled }}
          accessibilityLabel="Sign in as Driver"
          disabled={disabled}
          onPress={() => onChange('driver')}
          style={({ pressed }) => [
            styles.tab,
            pressed && !isDriver && styles.tabPressed,
          ]}>
          <Truck
            size={17}
            strokeWidth={2.2}
            color={isDriver ? Palette.surface : Palette.inkMuted}
          />
          <Text style={[styles.tabText, isDriver && styles.tabTextActive]}>Driver</Text>
        </Pressable>

        <Pressable
          accessibilityRole="tab"
          accessibilityState={{ selected: !isDriver, disabled }}
          accessibilityLabel="Sign in as Manager"
          disabled={disabled}
          onPress={() => onChange('manager')}
          style={({ pressed }) => [
            styles.tab,
            pressed && isDriver && styles.tabPressed,
          ]}>
          <ShieldCheck
            size={17}
            strokeWidth={2.2}
            color={!isDriver ? Palette.surface : Palette.inkMuted}
          />
          <Text style={[styles.tabText, !isDriver && styles.tabTextActive]}>Manager</Text>
        </Pressable>
      </View>
    </View>
  );
}

const pillShadow: ViewStyle = Platform.select<ViewStyle>({
  ios: Shadows.pill ?? {},
  android: {},
  default: { boxShadow: '0px 3px 10px rgba(37, 99, 235, 0.24)' },
});

const styles = StyleSheet.create({
  wrapper: {
    gap: 8,
  },
  label: {
    fontSize: 12,
    lineHeight: 16,
    fontWeight: '600',
    letterSpacing: 0.2,
    color: Palette.inkMuted,
  },
  track: {
    position: 'relative',
    flexDirection: 'row',
    alignItems: 'center',
    gap: SEGMENT_GAP,
    padding: TRACK_PADDING,
    borderRadius: Radii.lg,
    backgroundColor: Palette.surfaceMuted,
    borderWidth: 1,
    borderColor: Palette.border,
  },
  activePill: {
    position: 'absolute',
    top: TRACK_PADDING,
    bottom: TRACK_PADDING,
    left: TRACK_PADDING,
    borderRadius: Radii.md - 2,
    backgroundColor: Palette.primary,
    ...pillShadow,
  },
  tab: {
    flex: 1,
    height: 44,
    zIndex: 1,
    borderRadius: Radii.md - 2,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
  },
  tabPressed: {
    opacity: 0.72,
  },
  tabText: {
    fontSize: 14,
    lineHeight: 18,
    fontWeight: '600',
    color: Palette.inkMuted,
  },
  tabTextActive: {
    color: Palette.surface,
  },
});
