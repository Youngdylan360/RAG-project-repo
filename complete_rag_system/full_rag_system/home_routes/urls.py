from . import views
from django.urls import path

urlpatterns = [
    path('', views.homepage, name='homepage request'),
    path('home/', views.homepage, name='homepage request home'),
    path('query_llm/', views.invoke_llm, name='llm_endpoint')
]
