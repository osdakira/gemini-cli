/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Watsonx 認証情報管理するモジュール
 */

export interface WatsonxCredentials {
  apiKey?: string;
  projectId?: string;
  url?: string;
}

/**
 * 環境変数から Watsonx 認証情報を取得する
 */
export function getWatsonxCredentials(): WatsonxCredentials {
  return {
    apiKey: process.env['WATSONX_APIKEY'],
    projectId: process.env['WATSONX_PROJECT_ID'],
    url: process.env['WATSONX_URL'] || 'https://us-south.ml.cloud.ibm.com',
  };
}

/**
 * Watsonx 認証情報の妥当性を検証する
 */
export function validateWatsonxCredentials(
  credentials: WatsonxCredentials,
): boolean {
  if (!credentials.apiKey) {
    throw new Error(
      'WATSONX_APIKEY is required. Please set it in your .env file.',
    );
  }
  if (!credentials.projectId) {
    throw new Error(
      'WATSONX_PROJECT_ID is required. Please set it in your .env file.',
    );
  }
  if (!credentials.url) {
    throw new Error(
      'WATSONX_URL is required. Please set it in your .env file.',
    );
  }
  return true;
}

/**
 * 環境変数から Watsonx 認証情報を取得し、検証する
 * @throws {Error} 必要な認証情報が不足している場合
 */
export function getValidatedWatsonxCredentials(): Required<WatsonxCredentials> {
  const credentials = getWatsonxCredentials();
  validateWatsonxCredentials(credentials);
  // 検証後は必ずすべてのフィールドが存在する
  return credentials as Required<WatsonxCredentials>;
}
