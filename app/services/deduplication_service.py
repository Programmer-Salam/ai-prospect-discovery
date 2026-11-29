"""Section 3: social profile consolidation and duplicate detection (entity resolution).

Candidates are merged only on *identity signals*, using union-find:

1. Explicit link - a website/profile publishes the other profile (e.g. a restaurant's website
   links to its Instagram account). The owner themselves says the accounts belong together.
2. Shared public contact - the same validated email address or phone number.
3. Same handle on two platforms (e.g. ``@dcfootballfan`` on X and Instagram) AND compatible
   names - a handle alone could belong to two different people.

Two profiles are never merged because of a similar name alone, so different people who
share a common name stay separate prospects.
"""

from collections import defaultdict

from app.models import Assessment, Candidate
from app.utils.normalizers import name_similarity

MIN_HANDLE_LENGTH = 4
NAME_MATCH_THRESHOLD = 0.8


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self._parent = {item: item for item in items}

    def find(self, item: str) -> str:
        while self._parent[item] != item:
            self._parent[item] = self._parent[self._parent[item]]  # path halving
            item = self._parent[item]
        return item

    def union(self, first: str, second: str) -> None:
        root_first, root_second = self.find(first), self.find(second)
        if root_first != root_second:
            self._parent[root_second] = root_first


def consolidate(candidates: list[Candidate], assessments: dict[str, Assessment]) -> list[list[Candidate]]:
    """Group relevant candidates that belong to the same prospect. Order follows first appearance."""
    relevant = [c for c in candidates if c.id in assessments]
    groups = _UnionFind([c.id for c in relevant])

    by_url = {c.profile.url.casefold(): c for c in relevant}
    by_contact: defaultdict[str, list[str]] = defaultdict(list)
    by_handle: defaultdict[str, list[Candidate]] = defaultdict(list)

    for candidate in relevant:
        # 1. Explicit links published by the candidate itself.
        for linked in candidate.linked_profiles:
            other = by_url.get(linked.url.casefold())
            if other is not None:
                groups.union(candidate.id, other.id)
        # 2. Shared validated contact details.
        for contact in [*candidate.emails, *candidate.phones]:
            by_contact[contact].append(candidate.id)
        # 3. Handles (collected here, checked below together with names).
        handle = (candidate.profile.handle or "").casefold()
        if len(handle) >= MIN_HANDLE_LENGTH and not handle.isdigit():
            by_handle[handle].append(candidate)

    for ids in by_contact.values():
        for other_id in ids[1:]:
            groups.union(ids[0], other_id)

    for same_handle in by_handle.values():
        for index, first in enumerate(same_handle):
            for second in same_handle[index + 1 :]:
                if first.profile.platform is second.profile.platform:
                    continue
                similarity = name_similarity(assessments[first.id].name, assessments[second.id].name)
                if similarity >= NAME_MATCH_THRESHOLD:
                    groups.union(first.id, second.id)

    grouped: dict[str, list[Candidate]] = {}
    for candidate in relevant:
        grouped.setdefault(groups.find(candidate.id), []).append(candidate)
    return list(grouped.values())
