import { useEffect, useState } from "react";
import { api } from "../api/client";

/**
 * Snapshot images need the bearer token, which an <img src> cannot send.
 * Fetch as a blob through the authenticated axios client and show an object URL.
 */
export function SnapshotImage({
  url,
  alt,
  className,
}: {
  url: string;
  alt: string;
  className?: string;
}) {
  const [src, setSrc] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let objectUrl: string | null = null;
    let cancelled = false;
    setFailed(false);
    setSrc(null);
    // snapshot_url is a full /api/v1 path; the client baseURL already carries it.
    const path = url.replace(/^\/api\/v1/, "");
    api
      .get<Blob>(path, { responseType: "blob" })
      .then((res) => {
        if (cancelled) return;
        objectUrl = URL.createObjectURL(res.data);
        setSrc(objectUrl);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [url]);

  if (failed) return <span className="text-sm">Snapshot unavailable</span>;
  if (!src) return <span className="text-sm" role="status">Loading snapshot…</span>;
  return <img src={src} alt={alt} className={className} />;
}
