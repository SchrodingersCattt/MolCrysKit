"""Kinematics unit tests.

The explicit package marker keeps ``test_forward`` importable as
``kinematics.test_forward``; without it pytest's default "prepend" import mode
collides with ``tests/unit/operations/test_forward.py`` when the whole unit
suite is collected in one session.
"""
