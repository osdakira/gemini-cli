/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import { FinishReason } from '@google/genai';
import { watsonxLogger } from './fileLogger.js';

import type { WatsonXAI } from '@ibm-cloud/watsonx-ai';

/**
 * Watsonx response を Gemini response 形式に変換（非ストリーミング）
 */
export function convertWatsonxResponseToGemini(
  textChatResponse: WatsonXAI.TextChatResponse,
): any {
  watsonxLogger.debug(
    `Converting Watsonx response to Gemini: ${JSON.stringify(textChatResponse, null, 2)}`,
  );

  const firstChoice = textChatResponse.choices[0];
  const messageText = firstChoice?.message?.content ?? '';
  const toolCalls = firstChoice?.message?.tool_calls;

  // parts配列を構築
  const parts = buildParts(messageText, toolCalls);

  const geminiResponse = {
    candidates: [
      {
        content: {
          role: 'model',
          parts: parts.length > 0 ? parts : [{ text: '' }],
        },
        finishReason: firstChoice?.finish_reason?.toUpperCase() ?? 'UNKNOWN',
      },
    ],
    usageMetadata: buildUsageMeta(textChatResponse.usage),
    modelVersion: textChatResponse.model_id ?? 'unknown',
    responseId: textChatResponse.created_at ?? new Date().toISOString(),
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
  chatResponse: any,
): any | null {
  watsonxLogger.debug(
    `convertWatsonxStreamChunkToGemini called with: ${JSON.stringify(chatResponse)}`,
  );

  const firstChoice = chatResponse.choices?.[0];
  // choices が空の場合でも usage 情報がある場合は最終チャンクとして処理
  if (!firstChoice && chatResponse.usage) {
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
      modelVersion: chatResponse.model ?? chatResponse.model_id ?? 'unknown',
      responseId:
        chatResponse.id ?? chatResponse.created_at ?? new Date().toISOString(),
    };
  }

  if (!firstChoice) {
    watsonxLogger.debug('No firstChoice and no usage, returning null');
    return null;
  }

  // delta.content または message.content を取得
  const deltaContent =
    firstChoice.delta?.content ?? firstChoice.message?.content;

  // tool_calls の処理
  const toolCalls =
    firstChoice.delta?.tool_calls || firstChoice.message?.tool_calls;

  // parts配列を構築
  const parts = buildParts(deltaContent, toolCalls);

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
          finishReason:
            firstChoice.finish_reason?.toUpperCase() ?? 'NOT_FINISHED',
        },
      ],
      usageMetadata: buildUsageMeta(chatResponse.usage),
      modelVersion: chatResponse.model ?? chatResponse.model_id ?? 'unknown',
      responseId:
        chatResponse.id ?? chatResponse.created_at ?? new Date().toISOString(),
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
 * テキストコンテンツとtool_callsからparts配列を構築
 */
function buildParts(
  textContent: string | undefined,
  toolCalls: any[] | undefined,
): any[] {
  const parts: any[] = [];

  if (textContent) {
    parts.push({ text: textContent });
  }

  if (toolCalls && toolCalls.length > 0) {
    const functionCalls = convertWatsonxToolCallsToGemini(toolCalls);
    parts.push(...functionCalls);
  }

  return parts;
}

/**
 * Watsonx tool_calls を Gemini functionCall 形式に変換
 */
export function convertWatsonxToolCallsToGemini(toolCalls: any[]): any[] {
  return toolCalls.map((toolCall: any) => ({
    functionCall: {
      name: toolCall.function?.name || '',
      args: toolCall.function?.arguments
        ? typeof toolCall.function.arguments === 'string'
          ? JSON.parse(toolCall.function.arguments)
          : toolCall.function.arguments
        : {},
    },
  }));
}
