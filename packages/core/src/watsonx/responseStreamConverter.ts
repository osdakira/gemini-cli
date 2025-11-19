/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import type { Stream } from '@ibm-cloud/watsonx-ai';
import type { GenerateContentResponse, FunctionCall } from '@google/genai';
import { FinishReason } from '@google/genai';
import { watsonxLogger } from './fileLogger.js';

import type { WatsonXAI } from '@ibm-cloud/watsonx-ai';
import {
  convertWatsonxToolCallsToGemini,
  buildUsageMeta,
  mapFinishReason,
  buildParts,
  buildGeminiResponse,
} from './responseConverter.js';

/**
 * Watsonx ストリームを処理して Gemini 形式のチャンクを生成
 *
 * SSE形式（'data: ' プレフィックス）のストリームをパースし、
 * tool_calls の累積管理を含む完全な変換処理を行う
 *
 * @param stream - Watsonx SDK からの生ストリーム
 * @returns Gemini 形式のレスポンスを生成する AsyncGenerator
 */
export async function* processWatsonxStreamToGemini(
  stream: Stream<string>,
): AsyncGenerator<GenerateContentResponse> {
  const toolCallsAcc = new ToolCallsAccumulator();

  for await (const chunk of stream) {
    // watsonxLogger.debug(`chunk: ${JSON.stringify(chunk, null, 2)}`);

    // SSE形式のチェック: ' ' (6文字) で始まるか確認
    if (!chunk.startsWith('data: ')) {
      continue;
    }

    // ' ' プレフィックス（6文字）を除去してJSONをパース
    const jsonStr = chunk.substring(6).trim();
    const chatResponse: WatsonXAI.TextChatStreamResponse = JSON.parse(jsonStr);

    // watsonxLogger.debug(
    //   `chatResponse: ${JSON.stringify(chatResponse, null, 2)}`,
    // );

    // delta content を取得
    const firstChoice = chatResponse.choices?.[0];
    const deltaToolCalls = firstChoice?.delta?.tool_calls;
    const finishReason = firstChoice?.finish_reason;

    // tool_calls を累積
    if (deltaToolCalls && deltaToolCalls.length > 0) {
      toolCallsAcc.addChunk(deltaToolCalls);
    }

    // finish_reason が 'tool_calls' の場合、累積完了
    if (finishReason === 'tool_calls') {
      const geminiChunk = makeToolCallsResponse(toolCallsAcc, chatResponse);
      yield geminiChunk;
    } else {
      // tool_calls を含むチャンクは累積中のためスキップ
      if (deltaToolCalls && deltaToolCalls.length > 0) {
        // watsonxLogger.debug(
        //   'Accumulating tool calls, skipping chunk conversion',
        // );
        continue;
      }

      // テキストコンテンツのみの通常チャンク処理
      const geminiChunk = convertWatsonxStreamChunkToGemini(chatResponse);

      if (geminiChunk) {
        watsonxLogger.debug(
          `geminiChunk: ${JSON.stringify(geminiChunk, null, 2)}`,
        );

        yield geminiChunk;
      }
    }
  }
}

/**
 * Watsonx streaming chunk を Gemini streaming response 形式に変換
 */
export function convertWatsonxStreamChunkToGemini(
  chatResponse: WatsonXAI.TextChatStreamResponse,
): GenerateContentResponse | null {
  // watsonxLogger.debug(
  //   `convertWatsonxStreamChunkToGemini called with: ${JSON.stringify(chatResponse)}`,
  // );

  const firstChoice = chatResponse.choices?.[0];
  // choices が空の場合でも usage 情報がある場合は最終チャンクとして処理
  if (!firstChoice && chatResponse.usage) {
    watsonxLogger.debug(
      'Final chunk with usage info only - returning final response',
    );
    return makeUsageChunk(chatResponse);
  }

  if (!firstChoice) {
    // watsonxLogger.debug('No firstChoice and no usage, returning null');
    return null;
  }

  const deltaContent = firstChoice.delta?.content;
  const toolCalls = firstChoice.delta?.tool_calls ?? [];
  const functionCalls = convertWatsonxToolCallsToGemini(toolCalls);
  const parts = buildParts(deltaContent, functionCalls);

  // parts が空でも、finish_reason がある場合は変換
  if (parts.length > 0 || firstChoice.finish_reason) {
    // watsonxLogger.debug(
    //   `Returning chunk with parts.length=${parts.length}, finish_reason=${firstChoice.finish_reason}`,
    // );
    return buildGeminiResponse({
      parts,
      finishReason: mapFinishReason(firstChoice.finish_reason),
      usageMetadata: buildUsageMeta(chatResponse.usage),
      modelVersion: chatResponse.model_id,
      responseId: chatResponse.id ?? chatResponse.created_at,
      functionCalls: functionCalls.length > 0 ? functionCalls : undefined,
    });
  }

  // watsonxLogger.debug('No parts and no finish_reason, returning null');
  return null;
}

/**
 * 最終チャンク（usage情報のみ）を作成
 */
function makeUsageChunk(chatResponse: any): GenerateContentResponse {
  return buildGeminiResponse({
    parts: [{ text: '' }],
    finishReason: FinishReason.STOP,
    usageMetadata: buildUsageMeta(chatResponse.usage),
    modelVersion: chatResponse.model_id,
    responseId: chatResponse.id ?? chatResponse.created_at,
    functionCalls: undefined,
  });
}

/**
 * ストリーミング中のtool_callsを累積するための状態（内部用）
 */
interface AccumulatedToolCall {
  id?: string;
  name: string;
  arguments: string;
}

/**
 * tool_callsの累積状態を管理（内部用クラス）
 */
class ToolCallsAccumulator {
  private accumulated: Map<string, AccumulatedToolCall> = new Map();

  /**
   * ストリーミングチャンクからtool_callsを追加/更新
   */
  addChunk(toolCalls: WatsonXAI.TextChatToolCall[]): void {
    for (const toolCall of toolCalls) {
      const index = (toolCall as any).index ?? 0;
      const existing = this.accumulated.get(index);

      if (!existing) {
        // 新しいtool_callの開始
        this.accumulated.set(index, {
          id: toolCall.id,
          name: toolCall.function?.name || '',
          arguments: toolCall.function?.arguments || '',
        });
      } else {
        // 既存のtool_callに追加
        if (toolCall.function?.name) {
          existing.name += toolCall.function.name;
        }
        if (toolCall.function?.arguments) {
          existing.arguments += toolCall.function.arguments;
        }
        if (toolCall.id) {
          existing.id = toolCall.id;
        }
      }
    }
  }

  /**
   * 完了したtool_callsをFunctionCall配列に変換
   */
  getCompletedCalls(): FunctionCall[] {
    const completed: FunctionCall[] = [];

    for (const [index, toolCall] of this.accumulated.entries()) {
      let parsedArgs = {};
      if (toolCall.arguments) {
        try {
          parsedArgs = JSON.parse(toolCall.arguments);
        } catch (error) {
          watsonxLogger.error(
            `Failed to parse accumulated tool arguments at index ${index}: ${error}, arguments: ${toolCall.arguments}`,
          );
        }
      }

      completed.push({
        id: toolCall.id,
        name: toolCall.name,
        args: parsedArgs,
      });
    }

    this.clear();

    return completed;
  }

  /**
   * アキュムレータをクリア
   */
  clear(): void {
    this.accumulated.clear();
  }
}

function makeToolCallsResponse(
  toolCallsAcc: ToolCallsAccumulator,
  chatResponse: WatsonXAI.TextChatStreamResponse,
): GenerateContentResponse {
  const functionCalls = toolCallsAcc.getCompletedCalls();

  watsonxLogger.debug(
    `Yielding completed tool calls: ${JSON.stringify(functionCalls, null, 2)}`,
  );

  // tool_calls を含む Gemini レスポンスを構築
  const geminiChunk = buildGeminiResponse({
    parts: functionCalls.map((fc) => ({ functionCall: fc })),
    finishReason: undefined,
    usageMetadata: undefined,
    modelVersion: chatResponse.model_id,
    responseId: chatResponse.id,
    functionCalls,
  });
  return geminiChunk;
}
