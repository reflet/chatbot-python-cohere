"""チャットボットアプリケーションのメインファイル.

FlaskとCohere APIを使用してAIチャットボットを実装しています。
"""
import os

from dotenv import load_dotenv
import cohere
from flask import Flask, jsonify, render_template, request

# 環境変数を読み込む
load_dotenv()

app = Flask(__name__)

# Cohere APIキーを環境変数から取得
COHERE_API_KEY = os.getenv('COHERE_API_KEY')

# 使用するモデル名（環境変数で指定可能、デフォルトなし）
COHERE_MODEL = os.getenv('COHERE_MODEL')

if not COHERE_API_KEY:
    raise ValueError("COHERE_API_KEY環境変数が設定されていません。.envファイルを確認してください。")

if not COHERE_MODEL:
    raise ValueError(
        "COHERE_MODEL環境変数が設定されていません。\n"
        ".envファイルにCOHERE_MODEL=your_model_nameを追加してください。\n"
        "利用可能なモデルリスト: https://docs.cohere.com/docs/models#command"
    )

# Cohereクライアントを初期化（API v2を使用）
# https://docs.cohere.com/v1/docs/migrating-from-cogenerate-to-cochat
co = cohere.ClientV2(api_key=COHERE_API_KEY)

@app.route('/')
def index():
    """チャットボットのメインページを表示します.

    Returns:
        str: HTMLテンプレート（index.html）をレンダリングした結果
    """
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    """チャットメッセージを処理するエンドポイント.

    Cohere APIを使用してユーザーのメッセージに対するAIの応答を生成します。

    Returns:
        tuple: JSONレスポンスとHTTPステータスコード
            - 成功時: {'success': True, 'message': str}, 200
            - エラー時: {'success': False, 'error': str}, 500

    Raises:
        ValueError: メッセージが空の場合、400エラーを返します
    """
    try:
        data = request.json
        user_message = data.get('message', '')

        if not user_message:
            return jsonify({'error': 'メッセージが空です'}), 400

        # Cohere Chat APIを使用して応答を生成
        # messagesパラメータでユーザーメッセージを送信します
        # modelパラメータが必須です
        # モデル名は環境変数COHERE_MODELで指定可能です
        # 利用可能なモデル: https://docs.cohere.com/docs/models#command
        response = co.chat(
            model=COHERE_MODEL,
            messages=[
                {
                    'role': 'user',
                    'content': user_message,
                }
            ],
            max_tokens=300,
            temperature=0.7,
        )
        
        # V2ChatResponseからメッセージを取得する
        # 注意: response.message.contentはTextAssistantMessageResponseContentItemのリストです
        if hasattr(response, 'message') and response.message:
            # contentがリストの場合、各アイテムからテキストを抽出して結合する
            content_items = response.message.content
            if isinstance(content_items, list):
                # リスト内の各アイテムからテキストを抽出して結合する
                text_parts = []
                for item in content_items:
                    if hasattr(item, 'text'):
                        text_parts.append(item.text)
                    elif isinstance(item, str):
                        text_parts.append(item)
                    else:
                        text_parts.append(str(item))
                ai_message = ''.join(text_parts).strip()
            elif hasattr(content_items, 'text'):
                # contentが単一のオブジェクトでtext属性がある場合
                ai_message = content_items.text.strip()
            elif isinstance(content_items, str):
                # contentが文字列の場合
                ai_message = content_items.strip()
            else:
                # フォールバック
                ai_message = str(content_items).strip()
        else:
            # フォールバック: responseオブジェクトを文字列に変換
            ai_message = str(response).strip()

        return jsonify({
            'success': True,
            'message': ai_message,
        })

    except Exception as e:
        # エラーメッセージを詳細に表示
        error_message = str(e)
        # CohereのAPIエラーの場合、詳細情報を取得
        if hasattr(e, 'message'):
            error_message = e.message
        elif hasattr(e, 'body') and isinstance(e.body, dict):
            error_message = e.body.get('message', error_message)

        # モデルが見つからないエラーの場合、より詳細な情報を提供
        if 'not found' in error_message.lower() or 'model' in error_message.lower():
            error_message += (
                f'\n\n現在設定されているモデル: {COHERE_MODEL}\n'
                'このモデルは利用できない可能性があります。\n'
                '.envファイルのCOHERE_MODELを変更してください。\n'
                '利用可能なモデルリスト: https://docs.cohere.com/docs/models#command'
            )

        return jsonify({
            'success': False,
            'error': error_message,
            'hint': ('利用可能なモデルリストは '
                     'https://docs.cohere.com/docs/models#command '
                     'で確認してください'),
        }), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
