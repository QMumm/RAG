import { FileText } from 'lucide-react';

export function FileMark({ filename }: { filename: string }) {
  const ext = filename.split('.').pop()?.toLowerCase();
  return <span className={`file-mark file-mark-${ext === 'pdf' ? 'pdf' : ext === 'docx' ? 'doc' : 'text'}`}><FileText size={15} /></span>;
}
