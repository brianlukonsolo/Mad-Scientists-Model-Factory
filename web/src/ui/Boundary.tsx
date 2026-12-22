import { Component, type ReactNode } from "react";
import { useStore } from "../store";

interface Props { name: string; children: ReactNode; /** When this changes, the part is tried again by itself. */ on?: unknown; whole?: boolean; also?: { label: string; act: () => void } }

/** Keeps a crash inside one part of the screen, so that the rest goes on working, and offers ways to bring that part back. */
export class Boundary extends Component<Props, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) { return { error }; }
  componentDidUpdate(was: Props) { if (this.state.error && was.on !== this.props.on) this.setState({ error: null }); }
  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    const again = () => this.setState({ error: null });
    const { past, undo } = useStore.getState();
    return (
      <div className={`crash ${this.props.whole ? "whole" : ""}`} role="alert">
        <h2>{this.props.name} ran into a problem</h2>
        <p>Your work is safe. Try this part again, or reload the page.</p>
        <div className="tagrow">
          <button className="btn primary" onClick={again}>Try again</button>
          {past.length > 0 && <button className="btn" onClick={() => { undo(); again(); }}>Undo my last change</button>}
          {this.props.also && <button className="btn" onClick={() => { this.props.also!.act(); again(); }}>{this.props.also.label}</button>}
          <button className="btn" onClick={() => location.reload()}>Reload the page</button>
        </div>
        <details><summary>What went wrong</summary><pre className="errbox">{error.message}</pre></details>
      </div>
    );
  }
}
