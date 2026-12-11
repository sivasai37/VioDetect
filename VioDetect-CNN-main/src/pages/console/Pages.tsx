import { Link } from "react-router-dom";
import { PageTitle } from "@/components/console/ConsoleLayout";

export function ConsoleNotFound() {
  return (
    <>
      <PageTitle>Page not found</PageTitle>
      <p className="text-cc-soft m-0">
        No console page at this address. <Link to="/" className="text-cc-accent">Back to the Monitoring Wall</Link>.
      </p>
    </>
  );
}
