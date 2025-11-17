/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import { WatsonXAI } from '@ibm-cloud/watsonx-ai';
import { IamAuthenticator } from 'ibm-cloud-sdk-core';
import { getValidatedWatsonxCredentials } from './watsonxAuthProvider.js';
import { convertGeminiParamsToWatsonx } from './paramsConverter.js';
import {
  convertWatsonxResponseToGemini,
  convertWatsonxStreamChunkToGemini,
} from './responseConverter.js';
import type { ContentGenerator } from '../core/contentGenerator.js';
import { watsonxLogger } from './fileLogger.js';
import type {
  GenerateContentParameters,
  GenerateContentResponse,
} from '@google/genai';
type TextChatParams = Parameters<InstanceType<typeof WatsonXAI>['textChat']>[0];

/**
 * Watsonx SDK のラッパークラス
 * Gemini CLI の ContentGenerator インターフェースに合わせて設計
 */
export class WatsonxClientAdapter implements ContentGenerator {
  private readonly client: WatsonXAI;
  private readonly projectId: string;

  constructor() {
    const credentials = getValidatedWatsonxCredentials();

    this.projectId = credentials.projectId;

    const authenticator = new IamAuthenticator({ apikey: credentials.apiKey });
    this.client = WatsonXAI.newInstance({
      version: '2024-05-31',
      authenticator,
      serviceUrl: credentials.url,
    });
  }

  async generateContent(
    params: GenerateContentParameters,
    _userPromptId: string,
  ): Promise<GenerateContentResponse> {
    const watsonxParams: TextChatParams = convertGeminiParamsToWatsonx(
      params,
      this.projectId,
    );

    const response: WatsonXAI.Response<WatsonXAI.TextChatResponse> =
      await this.client.textChat(watsonxParams);

    // Watsonx SDK response: { result: TextChatResponse, status, statusText, headers }
    return convertWatsonxResponseToGemini(response.result);
  }

  /**
   * ストリーミング生成 (ContentGenerator インターフェースに合わせて実装)
   */
  async generateContentStream(
    params: GenerateContentParameters,
    _userPromptId: string,
  ): Promise<AsyncGenerator<GenerateContentResponse>> {
    const watsonxParams: TextChatParams = convertGeminiParamsToWatsonx(
      params,
      this.projectId,
    );

    try {
      // Watsonx SDK の textChatStream を使用
      const stream = await this.client.textChatStream(watsonxParams);

      async function* generator() {
        for await (const chunk of stream) {
          watsonxLogger.debug(`Stream chunk: ${JSON.stringify(chunk)}`);

          let chatResponse: any;
          if (typeof chunk === 'string') {
            if (!chunk.startsWith('data: ')) {
              continue;
            }

            const jsonStr = chunk.substring(6).trim();
            if (jsonStr === '[DONE]') {
              watsonxLogger.debug(`Received DONE message, ending stream`);
              break;
            }

            try {
              chatResponse = JSON.parse(jsonStr);
              watsonxLogger.debug(`Successfully parsed SSE data`);
            } catch (e) {
              watsonxLogger.error(
                `Failed to parse SSE chunk: ${e}, jsonStr was: ${jsonStr.substring(0, 150)}`,
              );
              continue;
            }
          } else {
            // オブジェクト形式の場合
            chatResponse = (chunk as any).result ?? chunk;
          }

          if (!chatResponse) {
            watsonxLogger.debug('No chatResponse to process, continuing');
            continue;
          }

          // Watsonx response chunk を Gemini 形式に変換
          const geminiChunk = convertWatsonxStreamChunkToGemini(chatResponse);

          if (geminiChunk) {
            watsonxLogger.debug(`Yielding gemini chunk`);
            yield geminiChunk;
          } else {
            watsonxLogger.debug(
              `convertWatsonxStreamChunkToGemini returned null, not yielding`,
            );
          }
        }
      }
      return generator();
    } catch (error) {
      watsonxLogger.error(`Stream error: ${error}`);
      throw new Error(`Watsonx streaming failed: ${error}`);
    }
  }

  /**
   * Watsonx のモデル一覧を取得
   */
  async listModels(): Promise<any> {
    return this.client.listFoundationModelSpecs();
  }

  /**
   * トークンカウント (ContentGenerator インターフェースに合わせて実装)
   */
  async countTokens(params: any): Promise<any> {
    watsonxLogger.debug('countTokens called');

    const input =
      typeof params['input'] === 'string'
        ? params['input']
        : typeof params['prompt'] === 'string'
          ? params['prompt']
          : JSON.stringify(params['input'] ?? params['prompt'] ?? '');

    // params.modelが指定されていない場合のフォールバック
    const modelId = params.model || 'ibm/granite-3-8b-instruct';

    try {
      const response = await this.client.tokenizeText({
        modelId,
        input,
        projectId: this.projectId,
      });

      const tokenCount = response.result.result.token_count;
      watsonxLogger.debug(`Token count: ${tokenCount}`);

      return {
        totalTokens: tokenCount,
      };
    } catch (error) {
      watsonxLogger.error(`Error counting tokens: ${error}`);
      return {
        totalTokens: 0,
      };
    }
  }

  /**
   * エンベディング (ContentGenerator インターフェースに合わせて実装)
   * Watsonx SDK には embedContent 機能がないため、ダミーを返します
   */
  async embedContent(_params: any): Promise<any> {
    return {
      embeddings: {
        values: [],
      },
    };
  }
}
