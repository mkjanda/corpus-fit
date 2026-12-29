import Markdown, { type Components, type Options } from "react-markdown";
import remarkGfm from "remark-gfm";

type MdNode = { type: string; value?: string; children?: MdNode[] };
type Processor = { data: () => object };

const SAFE_PROTOCOLS = new Set(["http:", "https:", "mailto:"]);

/** Return ``url`` when it is an absolute http, https, or mailto link. */
export function safeAnswerLink(url: string | undefined): string | null {
  if (!url) {
    return null;
  }
  try {
    const parsed = new URL(url);
    return SAFE_PROTOCOLS.has(parsed.protocol) ? parsed.href : null;
  } catch {
    return null;
  }
}

function preserveLineBreaks(node: MdNode) {
  if (!node.children) {
    return;
  }
  node.children = node.children.flatMap((child) => {
    if (child.type === "text" && child.value?.includes("\n")) {
      return child.value.split(/\r?\n/).flatMap((part, index) => {
        const text: MdNode = { type: "text", value: part };
        return index === 0 ? [text] : [{ type: "break" }, text];
      });
    }
    preserveLineBreaks(child);
    return [child];
  });
}

function remarkAnswerText(this: Processor) {
  const data = this.data() as { micromarkExtensions?: unknown[] };
  // Keep citation markers such as [1], [1]: source, and [^1] as literal text.
  (data.micromarkExtensions ??= []).push({
    disable: {
      null: ["definition", "gfmFootnoteDefinition", "gfmFootnoteCall", "gfmPotentialFootnoteCall"],
    },
  });
  return preserveLineBreaks;
}

const remarkPlugins: Options["remarkPlugins"] = [remarkGfm, remarkAnswerText];

const components: Components = {
  a: ({ href, title, children }) => {
    const safe = safeAnswerLink(href);
    if (!safe) {
      return <span>{children}</span>;
    }
    return (
      <a href={safe} title={title} target="_blank" rel="noopener noreferrer nofollow">
        {children}
      </a>
    );
  },
  img: ({ alt }) => (alt ? <span>{alt}</span> : null),
  table: ({ children }) => (
    <div className="answer-table">
      <table>{children}</table>
    </div>
  ),
  // Nest answer headings below the Answer panel's h2.
  h1: ({ children }) => <h3>{children}</h3>,
  h2: ({ children }) => <h4>{children}</h4>,
  h3: ({ children }) => <h5>{children}</h5>,
  h4: ({ children }) => <h6>{children}</h6>,
  h5: ({ children }) => <h6>{children}</h6>,
  h6: ({ children }) => <h6>{children}</h6>,
};

export default function AnswerMarkdown({ source }: { source: string }) {
  return (
    <div className="answer answer-markdown">
      <Markdown
        remarkPlugins={remarkPlugins}
        components={components}
        urlTransform={(url) => safeAnswerLink(url) ?? ""}
      >
        {source}
      </Markdown>
    </div>
  );
}
