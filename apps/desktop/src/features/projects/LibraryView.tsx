import { startTransition, useDeferredValue, useEffect, useState, type PropsWithChildren } from "react";
import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { open } from "@tauri-apps/plugin-dialog";
import { Music2, Upload } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import {
  api,
  getRuntimePlatform,
  getProjectSyncSummary,
  type ProjectSchema,
  type SourceTrack,
} from "../../lib/api";
import { formatLocalDateTime, normalizeApiDateTime } from "../../lib/datetime";
import { usePreferences } from "../../lib/preferences";
import {
  DURABLE_AUDIO_CAPABILITIES_QUERY_KEY,
  requireDurableAudioActionFormat,
} from "../../lib/durableAudio";
import { useLazyLoadSentinel } from "../../lib/useLazyLoadSentinel";
import { formatApiErrorMessage } from "./projectViewUtils";
import { useBeatBackendActionSelection } from "./hooks/useBeatBackendActionSelection";
import { useChordBackendActionSelection } from "./hooks/useChordBackendActionSelection";

const MAX_IMPORT_SELECTION = 25;
const LIBRARY_PROJECTS_PAGE_SIZE = 50;
const IMPORT_FILE_EXTENSIONS = ["mp3", "wav", "flac", "m4a", "aac", "ogg", "mp4", "webm"];
const ANDROID_IMPORT_MIME_ALIASES = ["audio/mp4", "audio/aac-adts"];
const SOURCE_SEARCH_DEBOUNCE_MS = 300;
const SOURCE_SEARCH_LIMIT = 10;
// Navidrome hands out 32-char hex ids; a bare long token stays on the raw-id path
// instead of firing a search that cannot match it.
const TRACK_ID_PATTERN = /^[A-Za-z0-9_-]{16,}$/;
const YOUTUBE_ID_PATTERN = /^[A-Za-z0-9_-]{11}$/;
const YOUTUBE_HOST_PATTERN = /(?:youtube\.com|youtu\.be)\//i;

function useDebouncedValue<T>(value: T, delayMs: number) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => setDebounced(value), delayMs);
    return () => window.clearTimeout(timer);
  }, [value, delayMs]);
  return debounced;
}

function looksLikeTrackId(value: string) {
  return TRACK_ID_PATTERN.test(value.trim());
}

function looksLikeYoutubeLink(value: string) {
  const trimmed = value.trim();
  return YOUTUBE_ID_PATTERN.test(trimmed) || YOUTUBE_HOST_PATTERN.test(trimmed);
}

function formatTrackSecondaryLine(track: SourceTrack) {
  const duration = formatDuration(track.duration_seconds);
  const album = track.album?.trim();
  if (album && duration !== "Unknown length") return `${album} · ${duration}`;
  return album || duration;
}

function formatTrackTitle(track: SourceTrack) {
  const title = track.title?.trim() || track.id;
  const artist = track.artist?.trim();
  return artist ? `${artist} — ${title}` : title;
}

function NavidromeSearchResults({
  tracks,
  isPending,
  isError,
  errorMessage,
  configured,
  available,
  query,
  isAddPending,
  onAdd,
}: {
  tracks: SourceTrack[];
  isPending: boolean;
  isError: boolean;
  errorMessage: string | null;
  configured: boolean;
  available: boolean;
  query: string;
  isAddPending: boolean;
  onAdd: (track: SourceTrack) => void;
}) {
  if (!query) {
    return null;
  }
  if (isError) {
    return (
      <p className="library-source-results__status" role="alert">
        {errorMessage ?? "Navidrome search failed."}
      </p>
    );
  }
  if (isPending) {
    return (
      <p className="library-source-results__status" aria-live="polite">
        Searching your library…
      </p>
    );
  }
  if (!configured) {
    return (
      <p className="library-source-results__status" aria-live="polite">
        Navidrome is not configured on the backend.
      </p>
    );
  }
  if (!available) {
    return (
      <p className="library-source-results__status" aria-live="polite">
        Navidrome is configured but could not be reached from the backend.
      </p>
    );
  }
  if (!tracks.length) {
    return (
      <p className="library-source-results__status" aria-live="polite">
        No matches in your library.
      </p>
    );
  }
  return (
    <ul aria-label="Navidrome search results" className="library-source-results">
      {tracks.map((track) => (
        <li className="library-source-results__row" key={track.id}>
          <div className="library-source-results__text">
            <span className="library-source-results__title">{formatTrackTitle(track)}</span>
            <span className="library-source-results__meta">
              {track.imported
                ? `${formatTrackSecondaryLine(track)} · already in the library`
                : formatTrackSecondaryLine(track)}
            </span>
          </div>
          <button
            aria-label={`Add ${formatTrackTitle(track)}`}
            className="button button--ghost button--small"
            disabled={isAddPending}
            onClick={() => onAdd(track)}
            type="button"
          >
            Add
          </button>
        </li>
      ))}
    </ul>
  );
}

function formatDuration(durationSeconds: number | null | undefined) {
  if (!durationSeconds) return "Unknown length";
  const minutes = Math.floor(durationSeconds / 60);
  const seconds = Math.round(durationSeconds % 60)
    .toString()
    .padStart(2, "0");
  return `${minutes}:${seconds}`;
}

function formatUpdatedAt(value: string | null) {
  const trimmed = value?.trim();
  if (!trimmed) {
    return { dateTime: null, label: "Unknown" };
  }

  return {
    dateTime: normalizeApiDateTime(trimmed),
    label: formatLocalDateTime(trimmed, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    }),
  };
}

function ProjectSummaryLink({
  children,
  project,
}: PropsWithChildren<{ isIOSRuntime: boolean; project: ProjectSchema }>) {
  return (
    <Link
      aria-label={`Open ${project.display_name} project`}
      className="project-card__link"
      to={`/projects/${project.id}`}
    >
      {children}
    </Link>
  );
}

function ProjectCard({ project, isIOSRuntime }: { project: ProjectSchema; isIOSRuntime: boolean }) {
  const { informationDensity } = usePreferences();
  const updatedAt = formatUpdatedAt(project.updated_at);
  const fileType = project.source_path.split(".").pop()?.toUpperCase() ?? "Audio";
  const syncSummary = getProjectSyncSummary(project);
  const syncReason = syncSummary.lockReason ? ` ${syncSummary.lockReason}` : "";

  return (
    <article className="project-card project-library-row">
      <ProjectSummaryLink isIOSRuntime={isIOSRuntime} project={project}>
        <span className="project-library-row__icon" aria-hidden="true">
          <Music2 />
        </span>

        <div className="project-card__title-block">
          <div className="project-card__title-row">
            <h2>{project.display_name}</h2>
            {syncSummary.showBadge ? (
              <span
                aria-label={`Sync status: ${syncSummary.label}.${syncReason}`}
                className={`sync-status-badge sync-status-badge--${syncSummary.state}`}
                title={syncSummary.lockReason ?? undefined}
              >
                {syncSummary.label}
              </span>
            ) : null}
          </div>
          {informationDensity === "detailed" ? (
            <span className="artifact-meta">{project.source_path}</span>
          ) : null}
        </div>

        <div className="project-library-row__cell project-library-row__cell--date">
          {updatedAt.dateTime ? (
            <time dateTime={updatedAt.dateTime}>{updatedAt.label}</time>
          ) : (
            <span>{updatedAt.label}</span>
          )}
        </div>

        <div className="project-card__stats" role="list" aria-label={`${project.display_name} summary`}>
          <span className="stat-chip" role="listitem">
            {fileType}
          </span>
          <span className="stat-chip" role="listitem">
            {formatDuration(project.duration_seconds)}
          </span>
          {informationDensity !== "minimal" ? (
            <span className="stat-chip" role="listitem">
              {project.channels ? `${project.channels} ch` : "Channels n/a"}
            </span>
          ) : null}
          {informationDensity === "detailed" ? (
            <span className="stat-chip" role="listitem">
              {project.sample_rate ? `${project.sample_rate} Hz` : "Sample rate n/a"}
            </span>
          ) : null}
        </div>

      </ProjectSummaryLink>

      {!isIOSRuntime ? (
        <details className="card-details">
          <summary>Show file details</summary>
          <dl className="details-grid details-grid--single-column">
            <div>
              <dt>Original Source</dt>
              <dd className="path">{project.source_path}</dd>
            </div>
            <div>
              <dt>Imported Audio</dt>
              <dd className="path">{project.imported_path}</dd>
            </div>
          </dl>
        </details>
      ) : null}
    </article>
  );
}

type ImportNotice = {
  activityLink?: boolean;
  message: string;
} & (
  | { kind: "duplicate"; projectId: string }
  | { kind: "summary" }
  | { kind: "warning" }
  | { kind: "error" }
);

type ImportPendingPhase = "picker" | "selected";

const importPendingCopy: Record<ImportPendingPhase, { buttonLabel: string; guidance: string }> = {
  picker: {
    buttonLabel: "Choosing files...",
    guidance: "Choose audio or video to import.",
  },
  selected: {
    buttonLabel: "Importing...",
    guidance: "Importing selected tracks locally. Local processing may continue in Activity.",
  },
};

type BatchImportSummary = {
  failures: Array<{ message: string }>;
  importedCount: number;
  skippedCount: number;
  failedCount: number;
};

type ImportMutationResult =
  | { kind: "none" }
  | { kind: "selectionLimit" }
  | { kind: "single"; project: ProjectSchema }
  | { kind: "batch"; summary: BatchImportSummary };

function normalizeImportSelection(selection: string | string[] | null): string[] {
  if (!selection) {
    return [];
  }
  return Array.isArray(selection) ? selection : [selection];
}

function getUniqueImportPaths(paths: string[]) {
  const seen = new Set<string>();
  const uniquePaths: string[] = [];
  let duplicateCount = 0;

  for (const path of paths) {
    if (seen.has(path)) {
      duplicateCount += 1;
      continue;
    }
    seen.add(path);
    uniquePaths.push(path);
  }

  return { duplicateCount, uniquePaths };
}

function pluralize(count: number, singular: string, plural = `${singular}s`) {
  return count === 1 ? singular : plural;
}

function formatBatchImportSummary({ importedCount, skippedCount, failedCount }: BatchImportSummary) {
  return `${importedCount} ${pluralize(importedCount, "track")} imported, ${skippedCount} ${pluralize(
    skippedCount,
    "duplicate",
  )} skipped, ${failedCount} failed.`;
}

function formatBatchFailureSummary(failures: BatchImportSummary["failures"]) {
  if (!failures.length) {
    return "";
  }

  const visibleFailures = failures.slice(0, 3);
  const hiddenFailureCount = failures.length - visibleFailures.length;
  const failureSummary = visibleFailures
    .map((failure) => trimTrailingPeriod(failure.message))
    .join("; ");
  return ` Failed: ${failureSummary}${hiddenFailureCount ? `; and ${hiddenFailureCount} more` : ""}.`;
}

function trimTrailingPeriod(value: string) {
  return value.replace(/[.]+$/, "");
}

function formatBatchImportNotice(summary: BatchImportSummary) {
  return `${formatBatchImportSummary(summary)}${formatBatchFailureSummary(summary.failures)}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isDuplicateProjectSourceError(error: unknown): error is Record<string, unknown> {
  return isRecord(error) && error.code === "DUPLICATE_PROJECT_SOURCE";
}

function getDuplicateImportNotice(error: unknown): ImportNotice | null {
  if (!isDuplicateProjectSourceError(error) || !isRecord(error.details)) {
    return null;
  }

  const projectId = error.details.project_id;
  const projectName = error.details.project_name;
  if (typeof projectId !== "string" || typeof projectName !== "string" || !projectId || !projectName) {
    return null;
  }

  return {
    kind: "duplicate",
    message: `This project is already imported with name "${projectName}".`,
    projectId,
  };
}

function getImportErrorNotice(error: unknown): ImportNotice {
  const duplicateNotice = getDuplicateImportNotice(error);
  if (duplicateNotice) {
    return duplicateNotice;
  }

  const message = getImportErrorMessage(error);
  return { kind: "error", message: `Could not import track. ${message}` };
}

function getImportErrorMessage(error: unknown) {
  return formatApiErrorMessage(error);
}

function getImportNoticeClassName(importNotice: ImportNotice) {
  if (importNotice.kind === "error") {
    return "panel library-import-notice panel--error";
  }
  if (importNotice.kind === "duplicate" || importNotice.kind === "warning") {
    return "panel library-import-notice panel--warning";
  }
  return "panel library-import-notice";
}

function getImportNoticeRole(importNotice: ImportNotice) {
  return importNotice.kind === "error" ? "alert" : "status";
}

export function LibraryView() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { defaultDurableAudioFormat, defaultStemModel, informationDensity } = usePreferences();
  const { beatBackendForAction } = useBeatBackendActionSelection();
  const { chordBackendForImport } = useChordBackendActionSelection();
  const [searchDraft, setSearchDraft] = useState("");
  const [importNotice, setImportNotice] = useState<ImportNotice | null>(null);
  const [importPendingPhase, setImportPendingPhase] = useState<ImportPendingPhase | null>(null);
  const [youtubeDraft, setYoutubeDraft] = useState("");
  const [navidromeDraft, setNavidromeDraft] = useState("");
  const deferredSearch = useDeferredValue(searchDraft.trim());
  const navidromeQuery = useDebouncedValue(navidromeDraft.trim(), SOURCE_SEARCH_DEBOUNCE_MS);
  const youtubePreviewRef = useDebouncedValue(youtubeDraft.trim(), SOURCE_SEARCH_DEBOUNCE_MS);
  const navidromeSearchQuery = useQuery({
    queryKey: ["sources", "navidrome", "search", navidromeQuery],
    enabled: navidromeQuery.length > 0 && !looksLikeTrackId(navidromeQuery),
    queryFn: () => api.searchNavidrome({ q: navidromeQuery, limit: SOURCE_SEARCH_LIMIT }),
  });
  const youtubePreviewQuery = useQuery({
    queryKey: ["sources", "youtube", "preview", youtubePreviewRef],
    enabled: looksLikeYoutubeLink(youtubePreviewRef),
    queryFn: () => api.previewYoutube(youtubePreviewRef),
  });
  const showSubtitle = informationDensity !== "minimal";
  const mobileCapabilitiesQuery = useQuery({
    queryKey: ["runtime", "mobile-capabilities"],
    queryFn: () => api.getMobileCapabilities(),
  });
  const isIOSHost = /\b(iPhone|iPad|iPod)\b/i.test(navigator.userAgent)
    || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const runtimePlatform = getRuntimePlatform() ?? mobileCapabilitiesQuery.data?.platform;
  const isIOSRuntime = runtimePlatform === "ios";
  const canShowLibrary = runtimePlatform != null || !isIOSHost || mobileCapabilitiesQuery.isSuccess;
  const modelsReady = runtimePlatform == null || mobileCapabilitiesQuery.isSuccess;

  const projectsQuery = useInfiniteQuery({
    queryKey: ["projects", deferredSearch],
    initialPageParam: 0,
    queryFn: ({ pageParam }) =>
      api.listProjects({
        ...(deferredSearch ? { search: deferredSearch } : {}),
        limit: LIBRARY_PROJECTS_PAGE_SIZE,
        offset: pageParam,
      }),
    getNextPageParam: (lastPage) =>
      lastPage.has_more ? lastPage.offset + lastPage.projects.length : undefined,
  });
  const {
    data: projectsData,
    fetchNextPage,
    hasNextPage,
    isError: isProjectsError,
    isFetchNextPageError,
    isFetching,
    isFetchingNextPage,
    isLoading: isProjectsLoading,
    isRefetchError,
    refetch: refetchProjects,
  } = projectsQuery;

  const importMutation = useMutation({
    mutationFn: async () => {
      const preferredFormat = defaultDurableAudioFormat;
      const { capabilities } = await queryClient.fetchQuery({
        queryKey: DURABLE_AUDIO_CAPABILITIES_QUERY_KEY,
        queryFn: api.getExportCapabilities,
        staleTime: Infinity,
      });
      const durableFormat = requireDurableAudioActionFormat(capabilities, preferredFormat);
      const selection = await open({
        directory: false,
        multiple: true,
        filters: [
          {
            name: "Audio / Video",
            extensions:
              capabilities.platform === "android"
                ? [...IMPORT_FILE_EXTENSIONS, ...ANDROID_IMPORT_MIME_ALIASES]
                : IMPORT_FILE_EXTENSIONS,
          },
        ],
      });
      const selectedPaths = normalizeImportSelection(selection);
      if (!selectedPaths.length) {
        return { kind: "none" } satisfies ImportMutationResult;
      }
      setImportPendingPhase("selected");
      const { duplicateCount, uniquePaths } = getUniqueImportPaths(selectedPaths);
      if (uniquePaths.length > MAX_IMPORT_SELECTION) {
        return { kind: "selectionLimit" } satisfies ImportMutationResult;
      }
      const beatBackendSelection = await beatBackendForAction();
      const backendSelection = await chordBackendForImport();
      const importPayload = {
        copy_into_project: true,
        ...(durableFormat.outputFormat ? { output_format: durableFormat.outputFormat } : {}),
        beat_backend: beatBackendSelection.beat_backend,
        chord_backend: backendSelection.backend,
        stem_model: defaultStemModel,
        ...(backendSelection.backend_fallback_from
          ? { chord_backend_fallback_from: backendSelection.backend_fallback_from }
          : {}),
      };

      if (selectedPaths.length === 1) {
        const sourcePath = uniquePaths[0];
        if (!sourcePath) {
          return { kind: "none" } satisfies ImportMutationResult;
        }
        const response = await api.importProject({
          source_path: sourcePath,
          ...importPayload,
        });
        return { kind: "single", project: response.project } satisfies ImportMutationResult;
      }

      let importedCount = 0;
      let skippedCount = duplicateCount;
      let failedCount = 0;
      const failures: BatchImportSummary["failures"] = [];

      for (const sourcePath of uniquePaths) {
        try {
          await api.importProject({
            source_path: sourcePath,
            ...importPayload,
          });
          importedCount += 1;
        } catch (error) {
          if (isDuplicateProjectSourceError(error)) {
            skippedCount += 1;
          } else {
            failedCount += 1;
            failures.push({ message: getImportErrorMessage(error) });
          }
        }
      }

      return {
        kind: "batch",
        summary: { failures, importedCount, skippedCount, failedCount },
      } satisfies ImportMutationResult;
    },
    onMutate: () => {
      setImportNotice(null);
      setImportPendingPhase("picker");
    },
    onSuccess: async (result) => {
      if (result.kind === "none") {
        return;
      }
      if (result.kind === "selectionLimit") {
        setImportNotice({ kind: "warning", message: "Select up to 25 tracks at a time." });
        return;
      }
      if (result.kind === "single") {
        setImportNotice(null);
        await queryClient.invalidateQueries({ queryKey: ["projects"] });
        navigate(`/projects/${result.project.id}`);
        return;
      }

      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["projects"] }),
      ]);
      setImportNotice({
        activityLink: result.summary.importedCount > 0,
        kind: result.summary.failedCount ? "warning" : "summary",
        message: formatBatchImportNotice(result.summary),
      });
    },
    onError: (error) => {
      setImportNotice(getImportErrorNotice(error));
    },
    onSettled: () => {
      setImportPendingPhase(null);
    },
  });

  const sourceImportMutation = useMutation({
    mutationFn: async ({ source, ref }: { source: "youtube" | "navidrome"; ref: string }) => {
      const preferredFormat = defaultDurableAudioFormat;
      const { capabilities } = await queryClient.fetchQuery({
        queryKey: DURABLE_AUDIO_CAPABILITIES_QUERY_KEY,
        queryFn: api.getExportCapabilities,
        staleTime: Infinity,
      });
      const durableFormat = requireDurableAudioActionFormat(capabilities, preferredFormat);
      const beatBackendSelection = await beatBackendForAction();
      const backendSelection = await chordBackendForImport();
      const payload = {
        ref: ref.trim(),
        ...(durableFormat.outputFormat ? { output_format: durableFormat.outputFormat } : {}),
        beat_backend: beatBackendSelection.beat_backend,
        chord_backend: backendSelection.backend,
        stem_model: defaultStemModel,
        ...(backendSelection.backend_fallback_from
          ? { chord_backend_fallback_from: backendSelection.backend_fallback_from }
          : {}),
      };
      const response =
        source === "youtube"
          ? await api.importFromYoutube(payload)
          : await api.importFromNavidrome(payload);
      return { source, project: response.project };
    },
    onMutate: () => {
      setImportNotice(null);
    },
    onSuccess: async (result) => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["projects"] }),
        queryClient.invalidateQueries({ queryKey: ["sources", "navidrome", "search"] }),
        queryClient.invalidateQueries({ queryKey: ["sources", "youtube", "preview"] }),
      ]);
      setImportNotice({
        kind: "summary",
        message: `Added "${result.project.display_name}" from ${
          result.source === "youtube" ? "YouTube" : "Navidrome"
        }.`,
      });
    },
    onError: (error) => {
      const message = getImportErrorMessage(error);
      setImportNotice({ kind: "error", message });
    },
  });

  const projectPages = projectsData?.pages ?? [];
  const projects = projectPages.flatMap((page) => page.projects);
  const loadedProjectCount = projects.length;
  const totalProjectCount = projectPages[0]?.total ?? 0;
  const hasLoadedAllProjects = loadedProjectCount >= totalProjectCount;
  const showInitialLoading = isProjectsLoading;
  const showInitialError = isProjectsError && !projects.length;
  const showList = projects.length > 0;
  const showEmptyState = !showInitialLoading && !isProjectsError && !projects.length;
  const showPaginationStatus = showList && !showInitialLoading && !showInitialError;
  const showRefetchError = isRefetchError && !isFetchNextPageError && projects.length > 0;
  const pendingImportCopy = importPendingPhase ? importPendingCopy[importPendingPhase] : null;
  const { loadNextPage: fetchNextProjectPage, sentinelRef: loadMoreSentinelRef } =
    useLazyLoadSentinel({
      enabled: canShowLibrary && showPaginationStatus && !isFetching && !isProjectsError,
      fetchNextPage,
      hasNextPage,
      isFetchingNextPage,
      rootMargin: "320px 0px",
    });

  return (
    <section className="screen">
      <div className="screen__header screen__header--library">
        <div className="screen__title-block">
          <p className="eyebrow">Library</p>
          <h1>Practice Projects</h1>
          {showSubtitle ? (
            <p className="screen__subtitle">
              {isIOSRuntime
                ? "Browse projects synced from a trusted desktop."
                : "Keep songs, saved mixes, and stem-ready practice sessions close to playback."}
            </p>
          ) : null}
        </div>
        {canShowLibrary && !isIOSRuntime ? <div className="screen__title-block">
          {!modelsReady && mobileCapabilitiesQuery.isPending ? <p role="status">Checking models…</p> : null}
          {!modelsReady && mobileCapabilitiesQuery.isError ? <div role="alert">Could not check models. <button type="button" onClick={() => void mobileCapabilitiesQuery.refetch()}>Retry</button></div> : null}
          <button
            className="button button--primary"
            onClick={() => importMutation.mutate()}
            disabled={!modelsReady || importMutation.isPending || isProjectsLoading || isProjectsError}
          >
            {pendingImportCopy ? pendingImportCopy.buttonLabel : "Import Track(s)"}
            <Upload aria-hidden="true" className="button__icon" />
          </button>
          {pendingImportCopy ? (
            <p className="screen__subtitle" role="status" aria-live="polite">
              {pendingImportCopy.guidance}
            </p>
          ) : null}
        </div> : null}
      </div>

      {!canShowLibrary ? (
        mobileCapabilitiesQuery.isPending ? (
          <div className="panel" role="status">Loading library...</div>
        ) : (
          <div className="panel panel--error" role="alert">
            Could not verify library support.
            <button onClick={() => void mobileCapabilitiesQuery.refetch()} type="button">Retry</button>
          </div>
        )
      ) : <>
      {importNotice ? (
        <div
          className={getImportNoticeClassName(importNotice)}
          role={getImportNoticeRole(importNotice)}
        >
          <span>{importNotice.message}</span>
          {importNotice.kind === "duplicate" ? (
            <Link className="button button--ghost button--small" to={`/projects/${importNotice.projectId}`}>
              Open project
            </Link>
          ) : null}
          {importNotice.activityLink ? (
            <Link className="button button--ghost button--small" to="/activity">
              View Activity
            </Link>
          ) : null}
        </div>
      ) : null}

      <div className="panel library-source-panel">
        <div className="library-source-panel__field">
          <label className="search-field">
            <span className="search-field__label">Add from YouTube</span>
            <input
              aria-label="YouTube URL or search"
              className="search-field__input"
              placeholder="YouTube URL or search"
              type="text"
              value={youtubeDraft}
              onChange={(event) => setYoutubeDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && youtubeDraft.trim()) {
                  sourceImportMutation.mutate({ source: "youtube", ref: youtubeDraft });
                }
              }}
            />
          </label>
          <button
            className="button button--primary"
            type="button"
            disabled={sourceImportMutation.isPending || !youtubeDraft.trim()}
            onClick={() => sourceImportMutation.mutate({ source: "youtube", ref: youtubeDraft })}
          >
            Add from YouTube
          </button>
        </div>
        {youtubePreviewQuery.isFetching || youtubePreviewQuery.isSuccess ? (
          <p className="library-source-preview" aria-live="polite">
            {youtubePreviewQuery.isFetching ? (
              "Resolving this YouTube link…"
            ) : (
              <>
                <span className="library-source-preview__title">
                  {youtubePreviewQuery.data?.suggested_display_name
                    ?? youtubePreviewQuery.data?.title
                    ?? "Could not resolve a title"}
                </span>
                {youtubePreviewQuery.data?.duration_seconds ? (
                  <span className="artifact-meta">
                    {` · ${formatDuration(youtubePreviewQuery.data.duration_seconds)}`}
                  </span>
                ) : null}
              </>
            )}
          </p>
        ) : null}
        <div className="library-source-panel__field">
          <label className="search-field">
            <span className="search-field__label">Add from Navidrome</span>
            <input
              aria-label="Navidrome track id or search"
              className="search-field__input"
              placeholder="Navidrome track id or search"
              type="text"
              value={navidromeDraft}
              onChange={(event) => setNavidromeDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && navidromeDraft.trim()) {
                  sourceImportMutation.mutate({ source: "navidrome", ref: navidromeDraft });
                }
              }}
            />
          </label>
          <button
            className="button button--primary"
            type="button"
            disabled={sourceImportMutation.isPending || !navidromeDraft.trim()}
            onClick={() => sourceImportMutation.mutate({ source: "navidrome", ref: navidromeDraft })}
          >
            {sourceImportMutation.isPending ? "Adding..." : "Add from Navidrome"}
          </button>
        </div>
        {looksLikeTrackId(navidromeQuery) ? (
          <p className="library-source-results__status" aria-live="polite">
            That looks like a track id — add it directly, or search by artist or title.
          </p>
        ) : (
          <NavidromeSearchResults
            available={navidromeSearchQuery.data?.available ?? false}
            configured={navidromeSearchQuery.data?.configured ?? false}
            errorMessage={
              navidromeSearchQuery.error ? getImportErrorMessage(navidromeSearchQuery.error) : null
            }
            isAddPending={sourceImportMutation.isPending}
            isError={navidromeSearchQuery.isError}
            isPending={navidromeSearchQuery.isPending}
            onAdd={(track) => sourceImportMutation.mutate({ source: "navidrome", ref: track.id })}
            query={navidromeQuery}
            tracks={navidromeSearchQuery.data?.tracks ?? []}
          />
        )}
      </div>

      <div className="panel library-toolbar">
        <label className="search-field">
          <span className="search-field__label">Search library</span>
          <input
            aria-label="Search projects"
            className="search-field__input"
            placeholder="Search by name or file path"
            type="search"
            value={searchDraft}
            onChange={(event) => {
              const nextValue = event.target.value;
              startTransition(() => {
                setSearchDraft(nextValue);
              });
            }}
          />
        </label>
        {!showInitialError ? (
          <div className="library-toolbar__summary" aria-live="polite">
            {deferredSearch ? (
              totalProjectCount ? (
                <span>
                  {hasLoadedAllProjects
                    ? `${totalProjectCount} match${totalProjectCount === 1 ? "" : "es"}`
                    : `${loadedProjectCount} of ${totalProjectCount} matches loaded`}{" "}
                  for "{deferredSearch}"
                </span>
              ) : (
                <span>No matches for "{deferredSearch}"</span>
              )
            ) : (
              <span>
                {hasLoadedAllProjects
                  ? `${totalProjectCount} project${totalProjectCount === 1 ? "" : "s"} ready`
                  : `${loadedProjectCount} of ${totalProjectCount} projects loaded`}
              </span>
            )}
          </div>
        ) : null}
      </div>

      {showInitialLoading ? (
        <div className="panel" role="status">
          Loading projects...
        </div>
      ) : null}
      {showInitialError ? (
        <div className="panel panel--error" role="alert">
          Could not load projects.{" "}
          <button onClick={() => void refetchProjects()} type="button">Retry</button>
        </div>
      ) : null}
      {showRefetchError ? (
        <div className="panel panel--error" role="alert">
          Could not refresh projects. Showing saved results.
        </div>
      ) : null}

      <div className="project-grid project-library-table">
        {showList ? (
          <>
            <div className="project-library-table__header" aria-hidden="true">
              <span />
              <span>Title</span>
              <span>Updated</span>
              <span>Format / Duration</span>
            </div>
            {projects.map((project) => (
              <ProjectCard isIOSRuntime={isIOSHost || isIOSRuntime} key={project.id} project={project} />
            ))}
          </>
        ) : showEmptyState ? (
          <div className="panel panel--empty">
            <h2>{deferredSearch ? "No matching projects" : "No projects yet"}</h2>
            <p>
              {deferredSearch
                ? "Try a different name or clear the search."
                : isIOSRuntime
                  ? "Pair with TuneForge on your desktop, then use Activity to sync projects here."
                  : "Import audio or video to create a local project. Processing stays on this device, and Activity shows queue progress."}
            </p>
          </div>
        ) : null}
      </div>

      {showPaginationStatus ? (
        <div
          aria-live="polite"
          className="library-load-more"
          ref={loadMoreSentinelRef}
        >
          {isFetchNextPageError ? (
            <>
              <span role="alert">Could not load more projects.</span>
              <button
                className="button button--ghost"
                disabled={isFetchingNextPage}
                onClick={fetchNextProjectPage}
                type="button"
              >
                Try again
              </button>
            </>
          ) : isFetchingNextPage ? (
            <span>Loading more projects...</span>
          ) : hasNextPage ? (
            <>
              <span>More projects load as you scroll.</span>
              <button
                className="button button--ghost"
                disabled={isFetchingNextPage}
                onClick={fetchNextProjectPage}
                type="button"
              >
                Load more projects
              </button>
            </>
          ) : (
            <span>All projects loaded.</span>
          )}
        </div>
      ) : null}
      </>}
    </section>
  );
}
