// Worker entry point: the phone and person detector off the page's thread (see detector.ts).
import { serveDetector, type WorkerScope } from "./detector";

serveDetector(self as unknown as WorkerScope);
