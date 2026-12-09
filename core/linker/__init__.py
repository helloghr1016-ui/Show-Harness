"""Linker rig backend: dual Rokae arms + LinkerHand dexterous hands via linker_lerobot.

* :mod:`core.linker.linker_interface` -- :class:`LinkerRig` (one shared
  ``LinkerArmHandRobot`` and its 50 Hz command thread) and :class:`LinkerArmView`, the
  per-arm duck-typed robot the Show-Harness controllers drive.
* :mod:`core.linker.dual_session` -- :class:`DualLinkerSession`, the dual observation
  contract (front + both wrists + per-arm state) over that rig.
* :mod:`core.linker.poses` -- the BEGIN joint poses read from the station's
  ``{side}_initial_pose.json`` files.

``linker_lerobot`` is imported lazily so the Franka / Piper paths never need it.
"""
