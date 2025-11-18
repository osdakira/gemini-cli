/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import type { Stream } from '@ibm-cloud/watsonx-ai';
import type { GenerateContentResponse, Part } from '@google/genai';
import { FinishReason, type FunctionCall } from '@google/genai';
import { watsonxLogger } from './fileLogger.js';

import type { WatsonXAI } from '@ibm-cloud/watsonx-ai';

/**
 * Watsonx response を Gemini response 形式に変換（非ストリーミング）
 */
export function convertWatsonxResponseToGemini(
  textChatResponse: WatsonXAI.TextChatResponse,
): GenerateContentResponse {
  watsonxLogger.debug(
    `Converting Watsonx response to Gemini: ${JSON.stringify(textChatResponse, null, 2)}`,
  );

  const firstChoice = textChatResponse.choices[0];

  const message = firstChoice?.message;
  const content = message?.content ?? '';

  const toolCalls = message?.tool_calls ?? [];
  const functionCalls = convertWatsonxToolCallsToGemini(toolCalls);
  const parts = buildParts(content, functionCalls);

  const geminiResponse: GenerateContentResponse = {
    candidates: [
      {
        content: {
          role: 'model',
          parts: parts.length > 0 ? parts : [{ text: '' }],
        },
        finishReason: mapFinishReason(firstChoice?.finish_reason),
      },
    ],
    usageMetadata: buildUsageMeta(textChatResponse.usage),
    modelVersion: textChatResponse.model_id ?? 'unknown',
    responseId: textChatResponse.created_at ?? new Date().toISOString(),
    text: undefined,
    data: undefined,
    functionCalls: undefined,
    executableCode: undefined,
    codeExecutionResult: undefined,
  };

  watsonxLogger.debug(
    `Transformed response: ${JSON.stringify(geminiResponse, null, 2)}`,
  );

  return geminiResponse;
}

/**
 * Watsonx streaming chunk を Gemini streaming response 形式に変換
 */
export function convertWatsonxStreamChunkToGemini(
  chatResponse: WatsonXAI.TextChatStreamResponse,
): GenerateContentResponse | null {
  watsonxLogger.debug(
    `convertWatsonxStreamChunkToGemini called with: ${JSON.stringify(chatResponse)}`,
  );

  const firstChoice = chatResponse.choices?.[0];
  // choices が空の場合でも usage 情報がある場合は最終チャンクとして処理
  if (!firstChoice && chatResponse.usage) {
    return makeLastChunk(chatResponse);
  }

  if (!firstChoice) {
    watsonxLogger.debug('No firstChoice and no usage, returning null');
    return null;
  }

  const deltaContent = firstChoice.delta?.content;
  const toolCalls = firstChoice.delta?.tool_calls ?? [];
  const functionCalls = convertWatsonxToolCallsToGemini(toolCalls);
  const parts = buildParts(deltaContent, functionCalls);

  // parts が空でも、finish_reason がある場合は変換
  if (parts.length > 0 || firstChoice.finish_reason) {
    watsonxLogger.debug(
      `Returning chunk with parts.length=${parts.length}, finish_reason=${firstChoice.finish_reason}`,
    );
    return {
      candidates: [
        {
          content: {
            role: 'model',
            parts: parts.length > 0 ? parts : [{ text: '' }],
          },
          finishReason: mapFinishReason(firstChoice.finish_reason),
        },
      ],
      usageMetadata: buildUsageMeta(chatResponse.usage),
      modelVersion: chatResponse.model_id ?? 'unknown',
      responseId:
        chatResponse.id ?? chatResponse.created_at ?? new Date().toISOString(),
      text: undefined,
      data: undefined,
      functionCalls: undefined,
      executableCode: undefined,
      codeExecutionResult: undefined,
    };
  }

  watsonxLogger.debug('No parts and no finish_reason, returning null');
  return null;
}

/**
 * Watsonx usage情報からGemini usageMeta形式を構築
 */
function buildUsageMeta(usage: any): any {
  if (!usage) {
    return undefined;
  }
  return {
    totalTokenCount:
      (usage.prompt_tokens ?? 0) + (usage.completion_tokens ?? 0),
    promptTokenCount: usage.prompt_tokens ?? 0,
    candidatesTokenCount: usage.completion_tokens ?? 0,
  };
}

/**
 * Watsonx tool_calls を Gemini functionCall 形式に変換
 */
export function convertWatsonxToolCallsToGemini(
  toolCalls: WatsonXAI.TextChatToolCall[],
): FunctionCall[] {
  return toolCalls.map((toolCall) => {
    let parsedArgs = {};
    try {
      // Watsonx returns arguments as a JSON string
      parsedArgs = JSON.parse(toolCall.function.arguments);
    } catch (error) {
      watsonxLogger.error(
        `Failed to parse tool arguments: ${error}, arguments: ${toolCall.function.arguments}`,
      );
    }

    return {
      id: toolCall.id,
      name: toolCall.function.name,
      args: parsedArgs,
    };
  });
}

function makeLastChunk(chatResponse: any): GenerateContentResponse {
  watsonxLogger.debug(
    'Final chunk with usage info only - returning final response',
  );
  return {
    candidates: [
      {
        content: {
          role: 'model',
          parts: [{ text: '' }],
        },
        finishReason: FinishReason.STOP,
      },
    ],
    usageMetadata: buildUsageMeta(chatResponse.usage),
    modelVersion: chatResponse.model_id ?? 'unknown',
    responseId:
      chatResponse.id ?? chatResponse.created_at ?? new Date().toISOString(),
    text: undefined,
    data: undefined,
    functionCalls: undefined,
    executableCode: undefined,
    codeExecutionResult: undefined,
  };
}

/**
 * Watsonx finish_reason を Gemini FinishReason enum に変換
 */
function mapFinishReason(
  watsonxFinishReason: string | undefined,
): FinishReason | undefined {
  if (!watsonxFinishReason) {
    return undefined;
  }

  const upperReason = watsonxFinishReason.toUpperCase();

  // Watsonx の finish_reason を Gemini の FinishReason にマッピング
  switch (upperReason) {
    case 'STOP':
    case 'END_TURN':
      return FinishReason.STOP;
    case 'MAX_TOKENS':
    case 'LENGTH':
      return FinishReason.MAX_TOKENS;
    case 'SAFETY':
    case 'CONTENT_FILTER':
      return FinishReason.SAFETY;
    case 'RECITATION':
      return FinishReason.RECITATION;
    case 'TOOL_CALLS':
    case 'FUNCTION_CALL':
      return FinishReason.STOP; // Tool calls は通常 STOP として扱う
    default:
      // 未知の理由の場合は OTHER を使用
      watsonxLogger.error(
        `Unknown finish_reason: ${watsonxFinishReason}, mapping to OTHER`,
      );
      return FinishReason.OTHER;
  }
}

/**
 * delta.content と tool_calls から Part[] を構築
 */
function buildParts(
  text: string | undefined,
  functionCalls: FunctionCall[],
): Part[] {
  const parts: Part[] = [];

  if (text) {
    parts.push({ text });
  }

  for (const functionCall of functionCalls) {
    parts.push({ functionCall });
  }

  return parts;
}

/**
 * ストリーミング中のtool_callsを累積するための状態（内部用）
 */
interface AccumulatedToolCall {
  id?: string;
  name: string;
  arguments: string;
  complete: boolean;
}

/**
 * tool_callsの累積状態を管理（内部用クラス）
 */
class ToolCallsAccumulator {
  private accumulated: Map<number, AccumulatedToolCall> = new Map();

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
          complete: false,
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
   * finish_reasonが'tool_calls'の場合、すべてのtool_callsを完了とマーク
   */
  markComplete(): void {
    for (const toolCall of this.accumulated.values()) {
      toolCall.complete = true;
    }
  }

  /**
   * 完了したtool_callsをFunctionCall配列に変換
   */
  getCompletedCalls(): FunctionCall[] {
    const completed: FunctionCall[] = [];

    for (const [index, toolCall] of this.accumulated.entries()) {
      if (!toolCall.complete) {
        continue;
      }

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
        id: toolCall.id || `tool-${index}`,
        name: toolCall.name,
        args: parsedArgs,
      });
    }

    return completed;
  }

  /**
   * アキュムレータをクリア
   */
  clear(): void {
    this.accumulated.clear();
  }
}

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
    // SSE形式のチェック: ' ' (6文字) で始まるか確認
    if (!chunk.startsWith('data: ')) {
      continue;
    }

    // ' ' プレフィックス（6文字）を除去してJSONをパース
    const jsonStr = chunk.substring(6).trim();
    const chatResponse: WatsonXAI.TextChatStreamResponse = JSON.parse(jsonStr);

    watsonxLogger.debug(
      `chatResponse: ${JSON.stringify(chatResponse, null, 2)}`,
    );

    // delta content を取得
    const choice = chatResponse.choices[0];
    const deltaToolCalls = choice?.delta?.tool_calls;
    const finishReason = choice?.finish_reason;

    // tool_calls を累積
    if (deltaToolCalls && deltaToolCalls.length > 0) {
      toolCallsAcc.addChunk(deltaToolCalls);
    }

    // finish_reason が 'tool_calls' の場合、累積完了
    if (finishReason === 'tool_calls') {
      toolCallsAcc.markComplete();
      const functionCalls = toolCallsAcc.getCompletedCalls();
      toolCallsAcc.clear();

      if (functionCalls.length > 0) {
        watsonxLogger.debug(
          `Yielding completed tool calls: ${JSON.stringify(functionCalls, null, 2)}`,
        );

        // tool_calls を含む Gemini レスポンスを直接作成
        const geminiChunk: GenerateContentResponse = {
          candidates: [
            {
              content: {
                role: 'model',
                parts: functionCalls.map((fc) => ({ functionCall: fc })),
              },
              finishReason: FinishReason.STOP,
            },
          ],
          usageMetadata: undefined,
          modelVersion: chatResponse.model_id || 'unknown',
          responseId: chatResponse.id || new Date().toISOString(),
          text: undefined,
          data: undefined,
          functionCalls,
          executableCode: undefined,
          codeExecutionResult: undefined,
        };

        yield geminiChunk;
      }
    } else {
      // tool_calls を含むチャンクは累積中のためスキップ
      if (deltaToolCalls && deltaToolCalls.length > 0) {
        watsonxLogger.debug(
          'Accumulating tool calls, skipping chunk conversion',
        );
        continue;
      }

      // テキストコンテンツのみの通常チャンク処理
      const geminiChunk = convertWatsonxStreamChunkToGemini(chatResponse);

      if (geminiChunk) {
        yield geminiChunk;
      }
    }
  }
}

// Made with Bob
