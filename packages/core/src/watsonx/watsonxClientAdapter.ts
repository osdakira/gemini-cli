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

/**
 * Watsonx SDK のラッパークラス
 * Gemini CLI の ContentGenerator インターフェースに合わせて設計
 */
export class WatsonxClientAdapter implements ContentGenerator {
  private client: WatsonXAI;
  private defaultProjectId: string;
  private defaultModelId: string = 'ibm/granite-3-8b-instruct';

  constructor() {
    const credentials = getValidatedWatsonxCredentials();

    this.defaultProjectId = credentials.projectId;

    const authenticator = new IamAuthenticator({ apikey: credentials.apiKey });
    this.client = WatsonXAI.newInstance({
      version: '2024-05-31',
      authenticator,
      serviceUrl: credentials.url,
    });
  }

  async generateContent(params: any, _userPromptId: string): Promise<any> {
    const watsonxParams = convertGeminiParamsToWatsonx(
      params,
      this.defaultModelId,
      this.defaultProjectId,
    );

    const response = await this.client.textChat(watsonxParams);

    // Watsonx SDK response: { result: TextChatResponse, status, statusText, headers }
    return convertWatsonxResponseToGemini(response.result);
  }

  /**
   * ストリーミング生成 (ContentGenerator インターフェースに合わせて実装)
   */
  async generateContentStream(
    params: any,
    _userPromptId: string,
  ): Promise<AsyncGenerator<any>> {
    const watsonxParams = convertGeminiParamsToWatsonx(
      params,
      this.defaultModelId,
      this.defaultProjectId,
    );

    try {
      // Watsonx SDK の textChatStream を使用
      const stream = await this.client.textChatStream(watsonxParams);

      async function* generator() {
        for await (const chunk of stream) {
          watsonxLogger.debug(`Stream chunk: ${JSON.stringify(chunk)}`);

          // Watsonx SDK は SSE 形式の文字列を返す場合がある
          let chatResponse: any;

          if (typeof chunk === 'string') {
            // SSE 形式のパース
            watsonxLogger.debug(
              `Checking if chunk starts with '': ${chunk.startsWith('')}`,
            );
            if (chunk.startsWith('')) {
              try {
                const jsonStr = chunk.substring(5).trim(); // "" の5文字を削除
                watsonxLogger.debug(
                  `Extracted JSON string (first 100 chars): ${jsonStr.substring(0, 100)}`,
                );
                if (jsonStr && jsonStr !== '[DONE]') {
                  chatResponse = JSON.parse(jsonStr);
                  watsonxLogger.debug(`Successfully parsed SSE data`);
                } else {
                  watsonxLogger.debug(`Skipping empty or DONE message`);
                }
              } catch (e) {
                watsonxLogger.error(
                  `Failed to parse SSE chunk: ${e}, jsonStr was: ${chunk.substring(0, 150)}`,
                );
                continue;
              }
            } else {
              // id: や event: などのメタデータ行はスキップ
              watsonxLogger.debug(
                `Skipping non-data line: ${chunk.substring(0, 30)}`,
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

          watsonxLogger.debug(
            `Processing chatResponse with convertWatsonxStreamChunkToGemini`,
          );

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

    try {
      const response = await this.client.tokenizeText({
        modelId: this.defaultModelId,
        input,
        projectId: this.defaultProjectId,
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
