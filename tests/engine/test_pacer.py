"""Unit tests for the unified `PacingProfile` and `ActionPacer` (`src/engine/pacer.py`)."""

from __future__ import annotations

import asyncio
import unittest

from core.types import HarnessConfig, RilEvent, RilText
from engine.pacer import ActionPacer, PacingProfile


class ActionPacerTest(unittest.IsolatedAsyncioTestCase):
    def test_profile_disables_all_delays_when_settle_zero(self) -> None:
        prof = PacingProfile.from_config(HarnessConfig(settle_ms=0))
        self.assertEqual(prof.min_press_gap_ms, 0)
        self.assertEqual(prof.repeat_cooldown_ms, 0)
        self.assertEqual(
            prof.plan_settle(RilEvent("key", ("escape",)), "«key!escape»").max_wait_ms, 0
        )

    def test_profile_classifies_all_action_modes(self) -> None:
        prof = PacingProfile.from_config(
            HarnessConfig(
                settle_ms=25,
                click_settle_ms=160,
                move_settle_ms=120,
                scroll_settle_ms=260,
                nav_settle_ms=260,
                noop_wait_ms=350,
            )
        )
        for ev, reply in (
            (RilEvent("key", ("escape",)), "«key!escape»"),
            (RilEvent("key", ("esc",)), "«key!esc»"),
            (RilEvent("key", ("super", "space")), "«key!super,space»"),
            (RilEvent("key", ("ctrl", "w")), "«key!ctrl,w»"),
            (RilEvent("key", ("return",)), "«key!return»"),
        ):
            plan = prof.plan_settle(ev, reply)
            self.assertEqual((plan.mode, plan.max_wait_ms), ("first_change", 260), reply)
            self.assertGreater(plan.poll_ms, 0, reply)

        click_p = prof.plan_settle(RilEvent("click", ("10", "20")), "«click!10,20»")
        self.assertEqual(
            (click_p.mode, click_p.initial_ms, click_p.max_wait_ms, click_p.debounce_ms),
            ("first_change", 80, 160, 15),
        )
        scroll_p = prof.plan_settle(RilEvent("scroll", ("-2", "500", "500")), "«scroll!-2,500,500»")
        self.assertEqual(
            (scroll_p.mode, scroll_p.initial_ms, scroll_p.max_wait_ms),
            ("stabilize", 60, 260),
        )
        drag_p = prof.plan_settle(RilEvent("drag", ("10", "10", "90", "90")), "«drag!10,10,90,90»")
        self.assertEqual(
            (drag_p.mode, drag_p.initial_ms, drag_p.max_wait_ms), ("stabilize", 40, 180)
        )
        move_p = prof.plan_settle(RilEvent("move", ("500", "500")), "«move!500,500»")
        self.assertEqual(
            (move_p.mode, move_p.initial_ms, move_p.max_wait_ms), ("first_change", 35, 120)
        )
        key_p = prof.plan_settle(RilEvent("key", ("a",)), "«key!a»")
        self.assertEqual(
            (key_p.mode, key_p.initial_ms, key_p.max_wait_ms), ("first_change", 25, 120)
        )
        type_p = prof.plan_settle(None, '«type!"hi"»')
        self.assertEqual(
            (type_p.mode, type_p.initial_ms, type_p.max_wait_ms), ("first_change", 25, 100)
        )

    def test_pre_delay_enforces_min_gap_and_anti_double_press(self) -> None:
        now = 1000.0
        prof = PacingProfile.from_config(
            HarnessConfig(settle_ms=40, min_press_gap_ms=90, repeat_cooldown_ms=450)
        )
        pacer = ActionPacer(prof, clock_ms=lambda: now)

        first = RilEvent("click", ("500", "500"))
        self.assertEqual(pacer.compute_pre_delay_ms(first, frame_changed=True), 0)
        pacer.record_step(first)

        # Different click 20 ms later -> enforce min_press_gap_ms (70 ms left).
        now = 1020.0
        far_click = RilEvent("click", ("800", "200"))
        self.assertEqual(pacer.compute_pre_delay_ms(far_click, frame_changed=True), 70)

        # Nearby click (dist <= 16) before frame changes -> repeat_cooldown_ms (430 ms left).
        near_click = RilEvent("click", ("510", "505"))
        self.assertEqual(pacer.compute_pre_delay_ms(near_click, frame_changed=False), 430)

        # Once frame changed and min_press_gap elapsed, no repeat block.
        now = 1120.0
        self.assertEqual(pacer.compute_pre_delay_ms(near_click, frame_changed=True), 0)

        # Same key chord repeated before frame changes -> repeat_cooldown_ms.
        chord = RilEvent("key", ("ctrl", "w"))
        pacer.record_step(chord)
        now = 1170.0
        self.assertEqual(pacer.compute_pre_delay_ms(chord, frame_changed=False), 400)

        # Scroll and typed text chunks never incur repeat cooldown.
        pacer.record_step(RilEvent("scroll", ("-3",)))
        self.assertEqual(
            pacer.compute_pre_delay_ms(RilEvent("scroll", ("-3",)), frame_changed=False), 0
        )
        pacer.record_step(RilText("пр"))
        self.assertEqual(pacer.compute_pre_delay_ms(RilText("ив"), frame_changed=False), 0)

    async def test_pace_before_execute_respects_cancel_and_reset(self) -> None:
        now = 0.0
        prof = PacingProfile.from_config(
            HarnessConfig(settle_ms=40, min_press_gap_ms=90, repeat_cooldown_ms=450)
        )
        pacer = ActionPacer(prof, clock_ms=lambda: now)
        ev = RilEvent("key", ("ctrl", "w"))
        pacer.record_step(ev)
        cancel = asyncio.Event()
        cancel.set()
        self.assertEqual(await pacer.pace_before_execute(ev, cancel, frame_changed=False), 450)
        pacer.reset()
        self.assertEqual(pacer.compute_pre_delay_ms(ev, frame_changed=False), 0)


if __name__ == "__main__":
    unittest.main()
