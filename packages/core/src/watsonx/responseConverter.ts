/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import type { GenerateContentResponse, Part } from '@google/genai';
import { type FunctionCall } from '@google/genai';
import { watsonxLogger } from './fileLogger.js';

import type { WatsonXAI } from '@ibm-cloud/watsonx-ai';
import { FinishReason } from '@google/genai';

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

  const geminiResponse = buildGeminiResponse({
    parts,
    finishReason: mapFinishReason(firstChoice?.finish_reason),
    usageMetadata: buildUsageMeta(textChatResponse.usage),
    modelVersion: textChatResponse.model_id,
    responseId: textChatResponse.created_at,
    functionCalls: functionCalls.length > 0 ? functionCalls : undefined,
  });

  watsonxLogger.debug(
    `Transformed response: ${JSON.stringify(geminiResponse, null, 2)}`,
  );

  return geminiResponse;
}

/**
 * Watsonx usage情報からGemini usageMeta形式を構築
 */
export function buildUsageMeta(usage: any): any {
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

/**
 * Watsonx finish_reason を Gemini FinishReason enum に変換
 */
export function mapFinishReason(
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
    case 'ATTEMPT_COMPLETION':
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
      // ツール呼び出しの場合はundefinedを返す（会話は継続中）
      return undefined;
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
export function buildParts(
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
 * 共通の GenerateContentResponse 構築パラメータ
 */
export interface GeminiResponseParams {
  parts: Part[];
  finishReason?: FinishReason;
  usageMetadata?: any;
  modelVersion?: string;
  responseId?: string;
  functionCalls?: FunctionCall[];
}

/**
 * GenerateContentResponse を構築する汎用ヘルパー関数
 */
export function buildGeminiResponse(
  params: GeminiResponseParams,
): GenerateContentResponse {
  const parts = params.parts.length > 0 ? params.parts : [{ text: '' }];
  return {
    candidates: [
      {
        content: {
          role: 'model',
          parts,
        },
        finishReason: params.finishReason,
      },
    ],
    usageMetadata: params.usageMetadata,
    modelVersion: params.modelVersion ?? 'unknown',
    responseId: params.responseId ?? new Date().toISOString(),
    text: undefined,
    data: undefined,
    functionCalls: params.functionCalls,
    executableCode: undefined,
    codeExecutionResult: undefined,
  };
}
