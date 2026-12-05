#!/usr/bin/env node
/**
 * Sakugra open-core MCP stdio server:
 *   node tools/sakugra-gate/src/openCoreMcpCli.ts
 * Speaks newline-delimited JSON-RPC 2.0 on stdin/stdout; see `openCoreMcp.ts` for the tools.
 */
import { startOpenCoreMcpStdioServer } from './openCoreMcp.ts';

startOpenCoreMcpStdioServer();
