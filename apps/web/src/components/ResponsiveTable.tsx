import React, { useId } from "react";

export interface TableColumn {
  key: string;
  label: string;
}

export interface ResponsiveTableProps<T> {
  caption: string;
  columns: TableColumn[];
  rows: T[];
  rowKey: (row: T, idx: number) => string;
  renderRowHeader: (row: T) => React.ReactNode;
  renderCell: (row: T, columnKey: string) => React.ReactNode;
  emptyMessage?: string;
}

/**
 * Accessible sticky-header responsive table using @container stacked cards on < 600px.
 */
export function ResponsiveTable<T>({
  caption,
  columns,
  rows,
  rowKey,
  renderRowHeader,
  renderCell,
  emptyMessage = "No records found.",
}: ResponsiveTableProps<T>) {
  const captionId = useId();
  const tableVars = columns.reduce<Record<string, string>>((acc, col, idx) => {
    acc[`--label-${idx + 1}`] = `"${col.label.replace(/"/g, '\\"')}"`;
    return acc;
  }, {});

  if (rows.length === 0) {
    return <div className="empty-state">{emptyMessage}</div>;
  }

  return (
    <div
      tabIndex={0}
      role="region"
      aria-labelledby={captionId}
      className="table-wrapper"
    >
      <table className="responsive-table" style={tableVars as React.CSSProperties}>
        <caption id={captionId} className="table-caption">
          {caption}
        </caption>
        <thead>
          <tr>
            {columns.map((col) => (
              <th key={col.key} scope="col">
                {col.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, idx) => (
            <tr key={rowKey(row, idx)}>
              <th scope="row">{renderRowHeader(row)}</th>
              {columns.slice(1).map((col) => (
                <td key={col.key}>{renderCell(row, col.key)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
