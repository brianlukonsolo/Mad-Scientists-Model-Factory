import { useSpeech } from "../speech";
import { useLearn } from "./state";

/** Read a small tooltip aloud while someone is learning with guidance, unless a lesson is being read to them. */
export function tipAloud(text: string) {
  const { on, id, say } = useSpeech.getState();
  const { guided, guide, page } = useLearn.getState();
  if (on && (page === null ? guide : guided) && !id?.startsWith("lesson:")) say("tip", [text]);
}
