"""GitHub release querying utilities."""

import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import httpx


@dataclass
class ReleaseInfo:
    """Information about a GitHub release.

    Attributes:
        owner: GitHub repository owner (user or organisation).
        repo: GitHub repository name.
        tag_name: Git tag for this release (e.g. ``"b4242"`` or ``"v0.5.10"``).
        name: Human-readable release title.
        published_at: UTC datetime when the release was published.
        prerelease: True if this is a pre-release.
        draft: True if this is a draft release.
        html_url: URL to the release page on GitHub.
        body: Release notes / changelog excerpt (may be empty).
        assets: List of release asset names (binaries, tarballs, etc.).
    """

    owner: str
    repo: str
    tag_name: str
    name: str
    published_at: datetime
    prerelease: bool = False
    draft: bool = False
    html_url: str = ""
    body: str = ""
    assets: list[str] = field(default_factory=list)

    @property
    def version(self) -> str:
        """Return a normalised version string stripped of leading 'v' or 'b'.

        Examples::

            ReleaseInfo(tag_name="v0.5.10", ...).version  # "0.5.10"
            ReleaseInfo(tag_name="b4242",   ...).version  # "4242"
        """
        return self.tag_name.lstrip("vbVB")


async def get_latest_release(
    owner: str,
    repo: str,
    include_prereleases: bool = False,
    timeout: float = 10.0,
) -> ReleaseInfo:
    """Fetch the latest release for a GitHub repository.

    Uses the GitHub REST API (unauthenticated, rate-limited to 60 req/h).
    Set the ``GITHUB_TOKEN`` environment variable to increase limits.

    Args:
        owner: GitHub repository owner.
        repo: GitHub repository name.
        include_prereleases: If True, consider pre-release tags; otherwise
            only return stable (non-prerelease, non-draft) releases.
        timeout: HTTP request timeout in seconds.

    Returns:
        A :class:`ReleaseInfo` dataclass for the latest matching release.

    Raises:
        httpx.HTTPStatusError: If the GitHub API returns a non-2xx status.
        httpx.TimeoutException: If the request exceeds ``timeout`` seconds.
        ValueError: If no matching releases are found for the repository.
    """
    url = f"https://api.github.com/repos/{owner}/{repo}/releases"

    headers: dict[str, str] = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    token: Optional[str] = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(url, headers=headers)
        response.raise_for_status()
        releases: list[dict] = response.json()  # type: ignore[assignment]

    if not include_prereleases:
        releases = [r for r in releases if not r.get("prerelease") and not r.get("draft")]

    if not releases:
        qualifier = "non-prerelease " if not include_prereleases else ""
        raise ValueError(
            f"No {qualifier}releases found for {owner}/{repo}."
        )

    release = releases[0]

    published_raw: str = release.get("published_at") or ""
    published_at: datetime
    if published_raw:
        published_at = datetime.fromisoformat(published_raw.rstrip("Z"))
    else:
        published_at = datetime.utcnow()

    assets: list[str] = [
        asset["name"]
        for asset in release.get("assets", [])
        if isinstance(asset, dict) and "name" in asset
    ]

    return ReleaseInfo(
        owner=owner,
        repo=repo,
        tag_name=release.get("tag_name", ""),
        name=release.get("name", "") or release.get("tag_name", ""),
        published_at=published_at,
        prerelease=bool(release.get("prerelease", False)),
        draft=bool(release.get("draft", False)),
        html_url=release.get("html_url", ""),
        body=release.get("body", "") or "",
        assets=assets,
    )
