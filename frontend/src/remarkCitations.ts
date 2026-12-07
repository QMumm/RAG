import type { Root, RootContent, Text } from 'mdast';
import { decodeString } from 'micromark-util-decode-string';
import type { VFile } from 'vfile';

function literalMarkers(text: Text, markdown: string) {
  const start = text.position?.start.offset;
  const end = text.position?.end.offset;
  if (start == null || end == null) return [];
  const rawLines = markdown.slice(start, end).split(/\r\n|\r|\n/);
  const valueLines = text.value.split(/(\r\n|\r|\n)/);
  const markers: { index: number; value: string; number: number }[] = [];
  let valueOffset = 0;

  rawLines.forEach((rawLine, line) => {
    const valueLine = valueLines[line * 2];
    if (valueLine === undefined) return;
    const decoded = decodeString(rawLine);
    // Continuation lines can contain blockquote/list prefixes omitted by mdast.
    const omittedPrefix = decoded.length - valueLine.length;
    if (omittedPrefix >= 0 && decoded.endsWith(valueLine)) {
      for (const match of rawLine.matchAll(/\[([1-9]\d*)\]/g)) {
        const prefix = rawLine.slice(0, match.index);
        if ((/\\+$/.exec(prefix)?.[0].length ?? 0) % 2 !== 0) continue;
        const index = decodeString(prefix).length - omittedPrefix;
        if (index < 0 || valueLine.slice(index, index + match[0].length) !== match[0]) continue;
        markers.push({ index: valueOffset + index, value: match[0], number: Number(match[1]) });
      }
    }
    valueOffset += valueLine.length + (valueLines[line * 2 + 1]?.length ?? 0);
  });
  return markers;
}

/** Enhance only prose: Markdown links, images, code and footnotes keep their meaning. */
export function remarkCitations(sourceCount: number) {
  return (tree: Root, file: VFile) => {
    const markdown = String(file);
    const visit = (parent: { children: RootContent[] }) => {
      for (let index = 0; index < parent.children.length; index += 1) {
        const child = parent.children[index];
        if (child.type === 'text') {
          const replacements: RootContent[] = [];
          let cursor = 0;
          for (const match of literalMarkers(child, markdown)) {
            const { number } = match;
            if (!Number.isSafeInteger(number) || number > sourceCount) continue;
            if (match.index > cursor) replacements.push({ type: 'text', value: child.value.slice(cursor, match.index) });
            replacements.push({
              type: 'link', url: '', children: [{ type: 'text', value: match.value }],
              data: { hName: 'button', hProperties: { 'data-citation-index': number - 1 } },
            });
            cursor = match.index + match.value.length;
          }
          if (!replacements.length) continue;
          if (cursor < child.value.length) replacements.push({ type: 'text', value: child.value.slice(cursor) });
          parent.children.splice(index, 1, ...replacements);
          index += replacements.length - 1;
        } else if ('children' in child && !['link', 'linkReference', 'footnoteDefinition'].includes(child.type)) {
          visit(child);
        }
      }
    };
    visit(tree);
  };
}
