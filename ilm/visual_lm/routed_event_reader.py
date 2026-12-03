"""Carry one frozen argument distribution along a predicted subject route."""

from numbers import Integral

import numpy as np


class RoutedArgumentReader:
    def __init__(self, base, router):
        self.base = base
        self.router = router

    @staticmethod
    def apply(base_posterior, direct, routing):
        """Apply one route on a page, with base_posterior(position) evaluated on demand.

        Positions are zero-based. The final position n denotes absence in the two
        argument distributions and direct in the donor distribution. Role 0 is
        actor and role 1 is undergoer.
        """
        actor, undergoer = direct
        donor, donor_role, child_role, donor_probs = routing
        n = len(actor) - 1
        shape = (n + 1,)
        if n < 1 or any(np.shape(p) != shape for p in (actor, undergoer, donor_probs)):
            raise ValueError(
                "Expected page-word probabilities followed by one final position"
            )

        if donor is None:
            return actor, undergoer
        if (
            isinstance(donor, bool)
            or not isinstance(donor, Integral)
            or not 0 <= donor <= n
        ):
            raise ValueError("Invalid donor position")
        if donor == n:
            return actor, undergoer
        for role in (donor_role, child_role):
            if (
                isinstance(role, bool)
                or not isinstance(role, Integral)
                or role not in (0, 1)
            ):
                raise ValueError(
                    "A routed subject requires a donor role and a child role"
                )

        donor_actor, donor_undergoer = base_posterior(int(donor))
        copied = (donor_actor, donor_undergoer)[donor_role]
        if np.shape(copied) != shape:
            raise ValueError("Donor argument distribution has different page support")
        return (copied, undergoer) if child_role == 0 else (actor, copied)

    def predict(self, words, predicate):
        """Return actor and undergoer distributions on the marked predicate's page."""
        words = tuple(words)

        def base_posterior(position):
            return self.base.predict(words, position)

        direct = base_posterior(predicate)
        routing = self.router.route(words, predicate)
        if routing[0] == predicate:
            raise ValueError("A predicate cannot be its own subject donor")
        return self.apply(base_posterior, direct, routing)
