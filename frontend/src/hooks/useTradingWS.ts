import { queryClient } from "../api/query-client";
import { useWebSocketMessages, type WsMessage } from "./useWebSocket";

function handleMessage(msg: WsMessage): void {
  if (msg.type === "position_update") {
    queryClient.invalidateQueries({ queryKey: ["/api/paper/positions"] });
  } else if (msg.type === "pnl_update") {
    queryClient.invalidateQueries({ queryKey: ["/api/paper/status"] });
  }
}

export function useTradingWS() {
  return useWebSocketMessages("trading", handleMessage);
}
